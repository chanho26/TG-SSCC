"""Variant of AttentionJPEGV3 with restart markers at the token-region boundaries.

Input: image, relevance on the 14 x 14 token grid, rate budget.
Output: payload and decoded image.
"""

from dataclasses import dataclass

import numpy as np

from implementation.source_coding.AttentionJPEGV2 import (
    attn_patch_block_rects_14x14,
    resize_bilinear_u8,
)
from implementation.source_coding.AttentionJPEGV3 import AttentionJPEGV3Codec
from implementation.source_coding.MyJPEG import (
    _HAS_NUMBA,
    _BitReader,
    _decode_one_block_from_stream_inplace,
    _huff_build_std_tables,
    _expected_block_counts,
    idct_islow_blocks,
    merge_blocks_8x8,
    inv_level_shift_s16_to_u8,
    ycbcr_to_rgb_jpeg,
    dequantize_blocks,
)
from implementation.source_coding.AttentionJPEG import (
    _QuantTableCache,
    dequantize_blocks_blockwise_444,
)

if _HAS_NUMBA:
    from implementation.source_coding.MyJPEG import idct_islow_blocks_fast as _idct_fn
else:
    _idct_fn = idct_islow_blocks

RST_MARKER_2ND_BYTE = 0xD0
RST_MARKER = bytes((0xFF, RST_MARKER_2ND_BYTE))


def _raw_span_to_logical_bits(data: bytes, start: int, end: int) -> int:
    """Counts the logical (unstuffed) bits of the raw byte range [start, end)."""
    i = start
    logical_bytes = 0
    while i < end:
        if data[i] == 0xFF and i + 1 < end and data[i + 1] == 0x00:
            i += 2
        else:
            i += 1
        logical_bytes += 1
    return logical_bytes * 8


def serialize_v4_img_bitstream(payload: dict, use_rst_marker: bool) -> bytes:
    """Concatenates the Y/Cb/Cr byte streams of the 196 patches."""
    patches = payload["patches"]
    n = len(patches)
    parts = []
    for i, patch in enumerate(patches):
        st = patch["streams"]
        parts.append(st["Y"]["bytes"])
        parts.append(st["Cb"]["bytes"])
        parts.append(st["Cr"]["bytes"])
        if use_rst_marker and i < n - 1:
            parts.append(RST_MARKER)
    return b"".join(parts)


def reconstruct_r_patch(keep_mask, keep_block_q: dict, degrade_q) -> np.ndarray:
    """Reproduces the expected rate per patch (R_patch) from the qmap (keep_mask/keep_block_q/degrade_q) alone."""
    from implementation.source_coding.rate_allocation import rd_R_of_Q
    R_patch = np.zeros(196, dtype=np.float64)
    for p in range(196):
        if keep_mask[p]:
            q_arr = np.asarray(keep_block_q.get(p, []), dtype=np.float64)
            R_patch[p] = float(np.sum(rd_R_of_Q(q_arr, 'keep'))) if q_arr.size else 0.0
        else:
            R_patch[p] = float(rd_R_of_Q(float(degrade_q[p]), 'deg'))
    return R_patch


def uep_patch_groups(R_patch, n_tiers: int = 3) -> list:
    """Splits the patches into n_tiers groups by descending R_patch quantiles (tier 0 = highest rate = most
    important = strongest protection)."""
    R = np.asarray(R_patch)
    sorted_idx = np.argsort(R)[::-1]
    n = len(sorted_idx)
    size = n // n_tiers
    groups = [sorted_idx[i * size:(i + 1) * size].tolist() for i in range(n_tiers)]
    groups[-1].extend(sorted_idx[n_tiers * size:].tolist())
    return groups


def serialize_v4_img_bitstream_uep(payload: dict, use_rst_marker: bool, n_tiers: int = 3) -> list:
    """Builds an independent byte stream (= transport block) per UEP tier."""
    keep_mask = payload["attn_v2"]["keep_mask_196"]
    keep_block_q = payload["keep_block_q"]
    degrade_q = payload["attn_v2"]["patch_q_196_u8"]
    R_patch = reconstruct_r_patch(keep_mask, keep_block_q, degrade_q)
    groups = uep_patch_groups(R_patch, n_tiers)
    patches = payload["patches"]
    result = []
    for idx_list in groups:
        n = len(idx_list)
        parts = []
        for i, p in enumerate(idx_list):
            st = patches[p]["streams"]
            parts.append(st["Y"]["bytes"])
            parts.append(st["Cb"]["bytes"])
            parts.append(st["Cr"]["bytes"])
            if use_rst_marker and i < n - 1:
                parts.append(RST_MARKER)
        result.append(b"".join(parts))
    return result


def _decode_component_plain(br: "_BitReader", comp: str, n_blocks: int,
                             huff_tables: dict) -> np.ndarray:
    """Decodes n_blocks consecutive blocks of one component (Y/Cb/Cr) on a shared _BitReader."""
    ht = huff_tables["Y" if comp == "Y" else "C"]
    dc_dec = ht["DC"]["dec"]
    ac_dec = ht["AC"]["dec"]

    blocks = np.zeros((n_blocks, 8, 8), dtype=np.int16)
    prev_dc = 0
    for i in range(n_blocks):
        prev_dc = _decode_one_block_from_stream_inplace(br, dc_dec, ac_dec, prev_dc, blocks[i])
    return blocks


def _decode_patch_group(
    patch_indices: list,
    rx_bytes: bytes,
    rects: np.ndarray,
    keep_mask: np.ndarray,
    keep_block_q: dict,
    degrade_q: np.ndarray,
    huff_tables: dict,
    qtbl_cache: "_QuantTableCache",
    use_rst_marker: bool,
    ycbcr_pad: np.ndarray,
    patch_decode_fail: "np.ndarray | None",
) -> None:
    """Self-terminating decoding of one rx_bytes (= one transport block) in the order of patch_indices, restored
    in place into ycbcr_pad."""
    total_bits = len(rx_bytes) * 8
    br = _BitReader(rx_bytes + b"\x00\x00", total_bits)
    buffer_exhausted = False
    n_local = len(patch_indices)

    for i, p in enumerate(patch_indices):
        by0, by1, bx0, bx1 = [int(x) for x in rects[p].tolist()]
        y0, y1, x0, x1 = by0 * 8, by1 * 8, bx0 * 8, bx1 * 8
        keep = bool(keep_mask[p])
        ph_true, pw_true = by1 - by0, bx1 - bx0
        Hp_p_true, Wp_p_true = ph_true * 8, pw_true * 8
        Hp_p, Wp_p = (Hp_p_true, Wp_p_true) if keep else (8, 8)
        n_blocks, _, _ = _expected_block_counts(Hp_p, Wp_p, "444")

        if buffer_exhausted:
            if patch_decode_fail is not None:
                patch_decode_fail[p] = True
            continue

        is_last = (i == n_local - 1)

        if use_rst_marker and not is_last:
            if br._nbits:
                br.set_valid_bits(total_bits)
                br.drop_bits(br._nbits)
            marker_pos = rx_bytes.find(RST_MARKER, br._byte_i)
            if marker_pos != -1:
                extra_bits = _raw_span_to_logical_bits(rx_bytes, br._byte_i, marker_pos)
                br.set_valid_bits(br.bits_read + extra_bits)
            else:
                br.set_valid_bits(total_bits)
        else:
            br.set_valid_bits(total_bits)

        comp_blocks = {c: np.zeros((n_blocks, 8, 8), dtype=np.int16) for c in ("Y", "Cb", "Cr")}
        patch_failed = False
        hit_eof = False
        for comp in ("Y", "Cb", "Cr"):
            try:
                comp_blocks[comp] = _decode_component_plain(br, comp, n_blocks, huff_tables)
                br.align_to_byte()
            except EOFError:
                patch_failed = True
                hit_eof = True
                break
            except ValueError:
                patch_failed = True
                break

        if patch_decode_fail is not None:
            patch_decode_fail[p] = patch_failed

        if not is_last:
            if use_rst_marker:
                found = False
                if not patch_failed:
                    found = br.try_consume_marker(RST_MARKER_2ND_BYTE)
                if not found:
                    if patch_decode_fail is not None:
                        patch_decode_fail[p] = True
                    br.set_valid_bits(total_bits)
                    scanned = br.scan_forward_to_marker(RST_MARKER_2ND_BYTE)
                    if not scanned:
                        buffer_exhausted = True
            elif hit_eof:
                buffer_exhausted = True
        elif hit_eof:
            buffer_exhausted = True

        if keep:
            q_arr = keep_block_q.get(p)
            if q_arr is not None:
                q_mcu = np.asarray(q_arr, dtype=np.uint8).reshape(-1)
                Yc = dequantize_blocks_blockwise_444(comp_blocks["Y"], q_mcu, is_luma=True, cache=qtbl_cache).astype(np.int32)
                Cbc = dequantize_blocks_blockwise_444(comp_blocks["Cb"], q_mcu, is_luma=False, cache=qtbl_cache).astype(np.int32)
                Crc = dequantize_blocks_blockwise_444(comp_blocks["Cr"], q_mcu, is_luma=False, cache=qtbl_cache).astype(np.int32)
            else:
                q = max(1, int(degrade_q[p]))
                qy_u16, qc_u16 = qtbl_cache.get(q)
                Yc = dequantize_blocks(comp_blocks["Y"], qy_u16).astype(np.int32)
                Cbc = dequantize_blocks(comp_blocks["Cb"], qc_u16).astype(np.int32)
                Crc = dequantize_blocks(comp_blocks["Cr"], qc_u16).astype(np.int32)
            Yp = merge_blocks_8x8(_idct_fn(Yc), Hp_p, Wp_p)
            Cbp = merge_blocks_8x8(_idct_fn(Cbc), Hp_p, Wp_p)
            Crp = merge_blocks_8x8(_idct_fn(Crc), Hp_p, Wp_p)
            ycbcr_pad[y0:y1, x0:x1, 0] = inv_level_shift_s16_to_u8(Yp.astype(np.int16))
            ycbcr_pad[y0:y1, x0:x1, 1] = inv_level_shift_s16_to_u8(Cbp.astype(np.int16))
            ycbcr_pad[y0:y1, x0:x1, 2] = inv_level_shift_s16_to_u8(Crp.astype(np.int16))
        else:
            q = max(1, int(degrade_q[p]))
            qy_u16, qc_u16 = qtbl_cache.get(q)
            Yc = dequantize_blocks(comp_blocks["Y"], qy_u16).astype(np.int32)
            Cbc = dequantize_blocks(comp_blocks["Cb"], qc_u16).astype(np.int32)
            Crc = dequantize_blocks(comp_blocks["Cr"], qc_u16).astype(np.int32)
            Y8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(_idct_fn(Yc), 8, 8).astype(np.int16))
            Cb8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(_idct_fn(Cbc), 8, 8).astype(np.int16))
            Cr8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(_idct_fn(Crc), 8, 8).astype(np.int16))
            patch_u8 = np.empty((Hp_p_true, Wp_p_true, 3), dtype=np.uint8)
            patch_u8[:, :, 0] = resize_bilinear_u8(Y8, Hp_p_true, Wp_p_true)
            patch_u8[:, :, 1] = resize_bilinear_u8(Cb8, Hp_p_true, Wp_p_true)
            patch_u8[:, :, 2] = resize_bilinear_u8(Cr8, Hp_p_true, Wp_p_true)
            ycbcr_pad[y0:y1, x0:x1, :] = patch_u8


def _new_ycbcr_pad(Hp: int, Wp: int) -> np.ndarray:
    ycbcr_pad = np.empty((Hp, Wp, 3), dtype=np.uint8)
    ycbcr_pad[:, :, 0] = np.uint8(128)
    ycbcr_pad[:, :, 1] = np.uint8(128)
    ycbcr_pad[:, :, 2] = np.uint8(128)
    return ycbcr_pad


def decode_v4_img_bitstream(
    rx_bytes: bytes,
    H: int,
    W: int,
    keep_mask: np.ndarray,
    keep_block_q: dict,
    degrade_q: np.ndarray,
    *,
    use_rst_marker: bool,
    qtbl_cache: "_QuantTableCache | None" = None,
    patch_decode_fail: "np.ndarray | None" = None,
) -> np.ndarray:
    """Reconstructs RGB from rx_bytes + H,W (SOF0) + quality map only, without the oracle (original payload)."""
    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    Hp = ((int(H) + 7) // 8) * 8
    Wp = ((int(W) + 7) // 8) * 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)
    huff_tables = _huff_build_std_tables()
    ycbcr_pad = _new_ycbcr_pad(Hp, Wp)

    _decode_patch_group(
        list(range(196)), rx_bytes, rects, keep_mask, keep_block_q, degrade_q,
        huff_tables, qtbl_cache, use_rst_marker, ycbcr_pad, patch_decode_fail,
    )

    rgb_pad = ycbcr_to_rgb_jpeg(ycbcr_pad)
    return rgb_pad[:H, :W, :].astype(np.uint8)


def decode_v4_img_bitstream_uep(
    rx_img_groups: list,
    H: int,
    W: int,
    keep_mask: np.ndarray,
    keep_block_q: dict,
    degrade_q: np.ndarray,
    *,
    use_rst_marker: bool,
    n_tiers: int = 3,
    qtbl_cache: "_QuantTableCache | None" = None,
    patch_decode_fail: "np.ndarray | None" = None,
) -> np.ndarray:
    """Reconstructs rx_img_groups (len==n_tiers), sent independently per UEP tier, without the oracle."""
    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    Hp = ((int(H) + 7) // 8) * 8
    Wp = ((int(W) + 7) // 8) * 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)
    huff_tables = _huff_build_std_tables()
    ycbcr_pad = _new_ycbcr_pad(Hp, Wp)

    R_patch = reconstruct_r_patch(keep_mask, keep_block_q, degrade_q)
    groups = uep_patch_groups(R_patch, n_tiers)
    for idx_list, rx_bytes in zip(groups, rx_img_groups):
        _decode_patch_group(
            idx_list, rx_bytes, rects, keep_mask, keep_block_q, degrade_q,
            huff_tables, qtbl_cache, use_rst_marker, ycbcr_pad, patch_decode_fail,
        )

    rgb_pad = ycbcr_to_rgb_jpeg(ycbcr_pad)
    return rgb_pad[:H, :W, :].astype(np.uint8)


@dataclass(frozen=True)
class AttentionJPEGV4Config:
    R_total: float = 0.08
    attn_power: float = 1.0
    use_rst_marker: bool = True


class AttentionJPEGV4Codec:
    """V4 codec."""

    def __init__(self, R_total: float = 0.08, attn_power: float = 1.0, use_rst_marker: bool = True):
        self.R_total = float(R_total)
        self.attn_power = float(attn_power)
        self.use_rst_marker = bool(use_rst_marker)
        self._qtbl_cache = _QuantTableCache()
        self._v3 = AttentionJPEGV3Codec(R_total=R_total, attn_power=attn_power)

    def encode(self, rgb_u8: np.ndarray, *, attn_14x14: np.ndarray, use_interp: bool = True, **kwargs) -> dict:
        payload = self._v3.encode(rgb_u8, attn_14x14=attn_14x14, use_interp=use_interp, **kwargs)
        payload["kind"] = "attn_jpeg_v4_patchwise"
        return payload

    def to_img_bitstream(self, payload: dict) -> bytes:
        return serialize_v4_img_bitstream(payload, self.use_rst_marker)

    def to_img_bitstream_groups(self, payload: dict, n_tiers: int = 3) -> list:
        """Returns the byte streams split per UEP tier (len==n_tiers)."""
        return serialize_v4_img_bitstream_uep(payload, self.use_rst_marker, n_tiers=n_tiers)

    def decode_from_wire(
        self,
        rx_img_bytes: bytes,
        H: int,
        W: int,
        keep_mask: np.ndarray,
        keep_block_q: dict,
        degrade_q: np.ndarray,
        patch_decode_fail: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Reconstructs from the received information only, without the oracle (original payload)."""
        return decode_v4_img_bitstream(
            rx_img_bytes, H, W, keep_mask, keep_block_q, degrade_q,
            use_rst_marker=self.use_rst_marker,
            qtbl_cache=self._qtbl_cache,
            patch_decode_fail=patch_decode_fail,
        )

    def decode_from_wire_groups(
        self,
        rx_img_groups: list,
        H: int,
        W: int,
        keep_mask: np.ndarray,
        keep_block_q: dict,
        degrade_q: np.ndarray,
        n_tiers: int = 3,
        patch_decode_fail: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Reconstructs from rx_img_groups (len==n_tiers) received per UEP tier, without the oracle."""
        return decode_v4_img_bitstream_uep(
            rx_img_groups, H, W, keep_mask, keep_block_q, degrade_q,
            use_rst_marker=self.use_rst_marker,
            n_tiers=n_tiers,
            qtbl_cache=self._qtbl_cache,
            patch_decode_fail=patch_decode_fail,
        )


def make_jpeg_codec(R_total: float = 0.08, attn_power: float = 1.0,
                     use_rst_marker: bool = True) -> AttentionJPEGV4Codec:
    return AttentionJPEGV4Codec(R_total=R_total, attn_power=attn_power, use_rst_marker=use_rst_marker)
