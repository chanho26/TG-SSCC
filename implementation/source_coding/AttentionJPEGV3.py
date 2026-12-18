"""Attention JPEG with the quality of each token region set by water-filling (used by TG-SSCC).

Input: image, relevance on the 14 x 14 token grid, rate budget.
Output: payload (quality map and JPEG data) and decoded image.
"""

import numpy as np
from typing import Any

from implementation.source_coding.AttentionJPEGV2 import (
    pool_patch_plane_to_8x8_u8,
    attn_patch_block_rects_14x14,
    attn_patch_block_counts_from_rects,
    jpeg_decode_v2_patchwise,
    _HAS_NUMBA,
)
from implementation.source_coding.MyJPEG import (
    rgb_to_ycbcr_jpeg,
    pad_to_mcu,
    split_into_blocks_8x8,
    fdct_islow_blocks,
    fdct_islow_blocks_fast,
    _huff_build_std_tables,
    huffman_encode_component_stream,
)
from implementation.source_coding.AttentionJPEG import (
    _QuantTableCache,
    quantize_islow_blocks_blockwise_444,
)
from utils.attention_utils import interpolate_attention_14x14
from implementation.source_coding.rate_allocation import (
    attention_map_to_quality_map_waterfilling_v3,
    _R_of_Q,
    _Q_opt_bisect_vec,
    _RD_KEEP,
)


def _batch_inner_wf(
    block_attn: np.ndarray,
    rects,
    keep_mask: np.ndarray,
    R_keep_patch: np.ndarray,
    n_bisect: int = 45,
) -> dict:
    """Vectorized inner water-filling of all keep patches, batched by patch size."""
    from collections import defaultdict

    _R_MIN_KEEP = _R_of_Q(1.0, *_RD_KEEP[:3])

    groups: dict = defaultdict(list)
    for p in range(196):
        if not keep_mask[p]:
            continue
        by0, by1, bx0, bx1 = [int(x) for x in rects[p].tolist()]
        ph, pw = by1 - by0, bx1 - bx0
        bw = block_attn[by0:by1, bx0:bx1].ravel().copy().astype(np.float64)
        bw = np.maximum(bw, 1e-12)
        groups[(ph, pw)].append((p, bw, float(R_keep_patch[p])))

    keep_block_q: dict = {}
    for (ph, pw), patches in groups.items():
        n_blocks = ph * pw
        n_p = len(patches)
        all_bw = np.stack([item[1] for item in patches])
        all_R  = np.array([item[2] for item in patches])
        target = np.maximum(n_blocks * all_R,
                            n_blocks * _R_MIN_KEEP)

        def sum_r_batch(lam_vec: np.ndarray) -> np.ndarray:
            """lam_vec: (n_p,) → sum of block rates (n_p,)."""
            lam = lam_vec[:, None]
            a, b, n, c, al, Ql, Qh = _RD_KEEP
            Q = _Q_opt_bisect_vec(lam, all_bw, 1.0, a, b, n, c, al, Ql, Qh)
            return _R_of_Q(Q, a, b, n).sum(axis=1)

        lam_lo = np.full(n_p, 1e-15)
        lam_hi = np.full(n_p, 1e6)
        for _ in range(n_bisect):
            lam_m = 0.5 * (lam_lo + lam_hi)
            s = sum_r_batch(lam_m)
            above = s > target
            lam_lo = np.where(above, lam_m, lam_lo)
            lam_hi = np.where(~above, lam_m, lam_hi)

        final_lam = 0.5 * (lam_lo + lam_hi)
        lam = final_lam[:, None]

        a, b, n, c, al, Ql, Qh = _RD_KEEP
        Q_blk = _Q_opt_bisect_vec(lam, all_bw, 1.0, a, b, n, c, al, Ql, Qh)
        Q_blk = np.clip(np.floor(Q_blk).astype(np.int32), 1, 100).astype(np.uint8)

        for i, (p, _, _) in enumerate(patches):
            keep_block_q[p] = Q_blk[i]

    return keep_block_q


def _interpolate_block_attention(attn_14x14: np.ndarray, Bh: int, Bw: int, H: int, W: int,
                                  *, use_interp: bool = True) -> np.ndarray:
    """14×14 patch attention → (Bh, Bw) block-level attention map."""
    return interpolate_attention_14x14(attn_14x14, Bh, Bw, W, H, use_interp=use_interp)


def jpeg_encode_v3_patchwise(
    rgb_u8: np.ndarray,
    attn_meta: dict,
    *,
    subsampling: str = "444",
    qtbl_cache: "_QuantTableCache | None" = None,
    **kwargs: Any,
) -> dict:
    """V3 patchwise encoding."""
    if subsampling != "444":
        raise NotImplementedError("subsampling='444' only")
    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    keep_mask_196  = np.asarray(attn_meta["keep_mask_196"],  dtype=np.bool_)
    patch_q_196_u8 = np.asarray(attn_meta["patch_q_196_u8"], dtype=np.uint8)
    keep_block_q: dict = attn_meta.get("keep_block_q", {})

    H, W = rgb_u8.shape[:2]
    huff_tables = _huff_build_std_tables()
    fdct_fn = fdct_islow_blocks_fast if _HAS_NUMBA else fdct_islow_blocks

    ycbcr = rgb_to_ycbcr_jpeg(rgb_u8)
    ycbcr_pad, (pad_h, pad_w) = pad_to_mcu(ycbcr, subsampling=subsampling)
    Hp, Wp = ycbcr_pad.shape[:2]

    y_edges_blk, x_edges_blk, rects = attn_patch_block_rects_14x14(Hp, Wp)
    counts = attn_patch_block_counts_from_rects(rects)

    Bw = Wp // 8

    Y_full  = split_into_blocks_8x8(ycbcr_pad[:, :, 0]).astype(np.int16) - np.int16(128)
    Cb_full = split_into_blocks_8x8(ycbcr_pad[:, :, 1]).astype(np.int16) - np.int16(128)
    Cr_full = split_into_blocks_8x8(ycbcr_pad[:, :, 2]).astype(np.int16) - np.int16(128)
    Yc_full  = fdct_fn(Y_full)
    Cbc_full = fdct_fn(Cb_full)
    Crc_full = fdct_fn(Cr_full)

    blk_ids_list: list = [None] * 196
    for _p in range(196):
        if keep_mask_196[_p]:
            _by0, _by1, _bx0, _bx1 = [int(x) for x in rects[_p].tolist()]
            blk_ids_list[_p] = np.array(
                [_by * Bw + _bx for _by in range(_by0, _by1) for _bx in range(_bx0, _bx1)],
                dtype=np.intp)

    deg_indices = np.where(~keep_mask_196)[0]
    _nd = len(deg_indices)
    Yd_s16  = np.empty((_nd, 8, 8), dtype=np.int16)
    Cbd_s16 = np.empty((_nd, 8, 8), dtype=np.int16)
    Crd_s16 = np.empty((_nd, 8, 8), dtype=np.int16)
    for _i, _p in enumerate(deg_indices):
        _by0, _by1, _bx0, _bx1 = [int(x) for x in rects[_p].tolist()]
        _y0, _y1 = _by0 * 8, _by1 * 8
        _x0, _x1 = _bx0 * 8, _bx1 * 8
        _ph, _pw  = int(_by1 - _by0), int(_bx1 - _bx0)
        _pv = ycbcr_pad[_y0:_y1, _x0:_x1, :]
        Yd_s16[_i]  = split_into_blocks_8x8(pool_patch_plane_to_8x8_u8(_pv[:, :, 0], _ph, _pw)).astype(np.int16) - 128
        Cbd_s16[_i] = split_into_blocks_8x8(pool_patch_plane_to_8x8_u8(_pv[:, :, 1], _ph, _pw)).astype(np.int16) - 128
        Crd_s16[_i] = split_into_blocks_8x8(pool_patch_plane_to_8x8_u8(_pv[:, :, 2], _ph, _pw)).astype(np.int16) - 128
    Yc_deg  = fdct_fn(Yd_s16)
    Cbc_deg = fdct_fn(Cbd_s16)
    Crc_deg = fdct_fn(Crd_s16)
    deg_idx_map = {int(_p): _i for _i, _p in enumerate(deg_indices)}

    patches: list[dict] = []
    for p in range(196):
        by0, by1, bx0, bx1 = [int(x) for x in rects[p].tolist()]
        y0, y1 = by0 * 8, by1 * 8
        x0, x1 = bx0 * 8, bx1 * 8
        ph, pw  = int(by1 - by0), int(bx1 - bx0)
        patch_view = ycbcr_pad[y0:y1, x0:x1, :]

        keep = bool(keep_mask_196[p])
        q    = max(1, int(patch_q_196_u8[p]))

        patch_entry: dict = {
            "p": int(p), "rect_blk": (by0, by1, bx0, bx1),
            "pix_xyxy": (y0, y1, x0, x1), "ph_pw_blk": (ph, pw),
            "nblocks": int(ph * pw), "keep": keep, "q": q,
            "mode": "keep" if keep else "blk1",
        }

        if keep:
            blk_ids = blk_ids_list[p]
            Yc  = Yc_full[blk_ids]
            Cbc = Cbc_full[blk_ids]
            Crc = Crc_full[blk_ids]

            if p in keep_block_q:
                q_mcu = keep_block_q[p].astype(np.uint8).reshape(-1)
                Yq  = quantize_islow_blocks_blockwise_444(Yc,  q_mcu, is_luma=True,  cache=qtbl_cache)
                Cbq = quantize_islow_blocks_blockwise_444(Cbc, q_mcu, is_luma=False, cache=qtbl_cache)
                Crq = quantize_islow_blocks_blockwise_444(Crc, q_mcu, is_luma=False, cache=qtbl_cache)
            else:
                qy, qc = qtbl_cache.get(q)
                from implementation.source_coding.MyJPEG import quantize_islow_blocks
                Yq  = quantize_islow_blocks(Yc,  qy)
                Cbq = quantize_islow_blocks(Cbc, qc)
                Crq = quantize_islow_blocks(Crc, qc)

            Hp_p, Wp_p = int(patch_view.shape[0]), int(patch_view.shape[1])

        else:
            _di = deg_idx_map[p]
            Yc  = Yc_deg[_di:_di+1]
            Cbc = Cbc_deg[_di:_di+1]
            Crc = Crc_deg[_di:_di+1]

            qy, qc = qtbl_cache.get(q)
            from implementation.source_coding.MyJPEG import quantize_islow_blocks
            Yq  = quantize_islow_blocks(Yc,  qy)
            Cbq = quantize_islow_blocks(Cbc, qc)
            Crq = quantize_islow_blocks(Crc, qc)
            Hp_p, Wp_p = 8, 8
            patch_entry["q_codec"] = q

        y_b,  y_bits  = huffman_encode_component_stream("Y",  Yq, Cbq, Crq, Hp_p, Wp_p, "444", huff_tables)
        cb_b, cb_bits = huffman_encode_component_stream("Cb", Yq, Cbq, Crq, Hp_p, Wp_p, "444", huff_tables)
        cr_b, cr_bits = huffman_encode_component_stream("Cr", Yq, Cbq, Crq, Hp_p, Wp_p, "444", huff_tables)

        patch_entry["streams"] = {
            "Y":  {"bytes": y_b,  "bits": int(y_bits)},
            "Cb": {"bytes": cb_b, "bits": int(cb_bits)},
            "Cr": {"bytes": cr_b, "bits": int(cr_bits)},
        }
        patches.append(patch_entry)

    return {
        "kind": "attn_jpeg_v2_patchwise",
        "subsampling": subsampling,
        "orig_hw": (int(H), int(W)),
        "pad_hw":  (int(Hp), int(Wp)),
        "pad_hw_added": (int(pad_h), int(pad_w)),
        "attn_v2": {
            "grid": 14,
            "keep_mask_196":  keep_mask_196,
            "patch_q_196_u8": patch_q_196_u8,
            "mapping_v2": {"Hp": int(Hp), "Wp": int(Wp),
                           "Bh": int(Hp//8), "Bw": int(Wp//8)},
            "y_edges_blk": y_edges_blk,
            "x_edges_blk": x_edges_blk,
            "patch_block_rects":  rects,
            "patch_block_counts": counts,
        },
        "patches": patches,
    }


class AttentionJPEGV3Codec:
    """V3 codec: decides keep/degrade and per-block quality from R_total alone."""

    def __init__(self, R_total: float = 0.08, attn_power: float = 1.0):
        self.R_total = float(R_total)
        self.attn_power = float(attn_power)
        self._qtbl_cache = _QuantTableCache()

    def encode(self, rgb_u8: np.ndarray, *, attn_14x14: np.ndarray, use_interp: bool = True, **kwargs) -> dict:
        H, W = rgb_u8.shape[:2]
        Hp = ((H + 7) // 8) * 8
        Wp = ((W + 7) // 8) * 8
        _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)

        block_attn = _interpolate_block_attention(attn_14x14, Hp // 8, Wp // 8, H, W, use_interp=use_interp)
        if self.attn_power != 1.0:
            block_attn = block_attn ** self.attn_power
        total = float(block_attn.sum())
        if total > 0:
            block_attn = block_attn / total

        patch_w = np.array([
            float(block_attn[rects[p][0]:rects[p][1], rects[p][2]:rects[p][3]].sum())
            for p in range(196)
        ], dtype=np.float64)

        keep_mask, q_deg_196, R_keep_sum, R_deg_patch, keep_block_q, lam_star = \
            attention_map_to_quality_map_waterfilling_v3(
                H, W, patch_w, self.R_total, block_attn=block_attn
            )

        patch_q = q_deg_196.copy()
        for p in range(196):
            if keep_mask[p]:
                patch_q[p] = int(np.round(keep_block_q[p].mean()))

        attn_meta = {
            "keep_mask_196":  keep_mask,
            "patch_q_196_u8": patch_q,
            "keep_block_q":   keep_block_q,
        }
        payload = jpeg_encode_v3_patchwise(rgb_u8, attn_meta, qtbl_cache=self._qtbl_cache)
        payload["keep_block_q"] = keep_block_q
        payload["R_patch"]      = np.where(keep_mask, R_keep_sum, R_deg_patch)
        payload["lam_star"]     = lam_star
        payload["block_attn"]   = block_attn
        payload["patch_w"]      = patch_w
        return payload

    def decode(self, payload: dict, patch_decode_fail: "np.ndarray | None" = None) -> np.ndarray:
        return jpeg_decode_v2_patchwise(payload, patch_decode_fail=patch_decode_fail)


def make_jpeg_codec(R_total: float = 0.08, attn_power: float = 1.0) -> AttentionJPEGV3Codec:
    return AttentionJPEGV3Codec(R_total=R_total, attn_power=attn_power)
