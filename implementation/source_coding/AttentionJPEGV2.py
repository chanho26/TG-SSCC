"""Attention JPEG with a quality per token region of the 14 x 14 grid.

Input: image, relevance on the 14 x 14 token grid.
Output: JPEG payload and decoded image.
"""
import os
os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
os.environ.setdefault("KMP_WARNINGS", "0")
os.environ.setdefault("KMP_SETTINGS", "0")

import numpy as np
from dataclasses import dataclass
from typing import Any
import inspect

from implementation.source_coding.MyJPEG import (
    _HAS_NUMBA,
    _HAS_CYHUFF,
    rgb_to_ycbcr_jpeg,
    ycbcr_to_rgb_jpeg,
    pad_to_mcu,
    subsample_chroma,
    upsample_chroma,
    level_shift_u8_to_s16,
    inv_level_shift_s16_to_u8,
    split_into_blocks_8x8,
    merge_blocks_8x8,
    fdct_islow_blocks,
    idct_islow_blocks,
    make_quant_tables,
    quantize_islow_blocks,
    dequantize_blocks,
    _expected_block_counts,
    _huff_build_std_tables,
    huffman_encode_component_stream,
    huffman_decode_component_stream_into_blocks,
    huffman_backend_info,
)

from implementation.source_coding.AttentionJPEG import (
    _clamp_quality_to_u8,
    _validate_quality_mcu_444,
    _QuantTableCache,
    quantize_islow_blocks_blockwise_444,
    dequantize_blocks_blockwise_444,
)

if _HAS_NUMBA:
    from implementation.source_coding.MyJPEG import fdct_islow_blocks_fast, idct_islow_blocks_fast


def _coef_buf(shape):
    if os.environ.get('V2_DECODE_LEGACY_EMPTY') == '1':
        return np.empty(shape, dtype=np.int16)
    return np.zeros(shape, dtype=np.int16)


def _edges_14(n: int) -> np.ndarray:
    """Return 15 integer edges that partition [0, n] into 14 nearly-equal bins."""
    nn = int(n)
    if nn < 0:
        raise ValueError(f"n must be nonnegative, got {n}")
    e = np.rint(np.linspace(0, nn, 15, dtype=np.float64)).astype(np.int32)
    e[0] = 0
    e[-1] = nn
    e = np.maximum.accumulate(e)
    return e


def attn_patch_block_rects_14x14(Hp: int, Wp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 14x14 attention patch rectangles on the JPEG 8x8 block grid."""
    Hp = int(Hp)
    Wp = int(Wp)
    if (Hp % 8) != 0 or (Wp % 8) != 0:
        raise ValueError(f"Hp/Wp must be multiples of 8, got {(Hp, Wp)}")

    Bh = Hp // 8
    Bw = Wp // 8

    y_edges = _edges_14(Bh)
    x_edges = _edges_14(Bw)

    rects = np.empty((14 * 14, 4), dtype=np.int32)
    k = 0
    for py in range(14):
        by0 = int(y_edges[py])
        by1 = int(y_edges[py + 1])
        for px in range(14):
            bx0 = int(x_edges[px])
            bx1 = int(x_edges[px + 1])
            rects[k, 0] = by0
            rects[k, 1] = by1
            rects[k, 2] = bx0
            rects[k, 3] = bx1
            k += 1

    return y_edges, x_edges, rects


def attn_patch_block_counts_from_rects(rects_196x4: np.ndarray) -> np.ndarray:
    """Return per-patch block counts from rects returned by attn_patch_block_rects_14x14."""
    r = np.asarray(rects_196x4)
    if r.shape != (196, 4):
        raise ValueError(f"rects must be (196,4), got {r.shape}")
    by = (r[:, 1] - r[:, 0]).astype(np.int32)
    bx = (r[:, 3] - r[:, 2]).astype(np.int32)
    return (by * bx).astype(np.int32)


def attn_patch_block_flat_indices(rect: np.ndarray, Bw: int) -> np.ndarray:
    """Expand a single (by0,by1,bx0,bx1) rectangle to flat block indices."""
    by0, by1, bx0, bx1 = [int(x) for x in np.asarray(rect).tolist()]
    Bw = int(Bw)
    if Bw <= 0:
        raise ValueError("Bw must be positive")
    if by1 < by0 or bx1 < bx0:
        raise ValueError(f"invalid rect: {(by0, by1, bx0, bx1)}")
    if (by1 - by0) == 0 or (bx1 - bx0) == 0:
        return np.zeros((0,), dtype=np.int32)

    by = np.arange(by0, by1, dtype=np.int32)[:, None]
    bx = np.arange(bx0, bx1, dtype=np.int32)[None, :]
    return (by * Bw + bx).reshape(-1)


def pool_patch_plane_to_8x8_u8(plane_u8: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """Pool a patch plane (ph*8, pw*8) to a single 8x8 uint8 block by averaging."""
    if plane_u8.dtype != np.uint8 or plane_u8.ndim != 2:
        raise ValueError(f"plane_u8 must be uint8 2D, got {plane_u8.dtype} {plane_u8.shape}")
    ph = int(ph)
    pw = int(pw)
    if ph <= 0 or pw <= 0:
        raise ValueError(f"ph/pw must be positive, got {(ph, pw)}")
    H, W = plane_u8.shape
    if H != ph * 8 or W != pw * 8:
        raise ValueError(f"plane shape mismatch: got {(H, W)} expected {(ph*8, pw*8)}")

    a = plane_u8.reshape(8, ph, 8, pw).transpose(0, 2, 1, 3).astype(np.int32)
    area = ph * pw
    s = a.sum(axis=(2, 3), dtype=np.int32)
    out = (s + (area // 2)) // area
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_bilinear_u8(src_u8: np.ndarray, Ht: int, Wt: int) -> np.ndarray:
    """Resize a 2D uint8 plane with bilinear interpolation."""
    if src_u8.dtype != np.uint8 or src_u8.ndim != 2:
        raise ValueError(f"src_u8 must be uint8 2D, got {src_u8.dtype} {src_u8.shape}")
    Hs, Ws = src_u8.shape
    Ht = int(Ht)
    Wt = int(Wt)
    if Ht <= 0 or Wt <= 0:
        raise ValueError(f"Ht/Wt must be positive, got {(Ht, Wt)}")
    if Hs == Ht and Ws == Wt:
        return src_u8.copy()
    if Hs == 1 and Ws == 1:
        return np.full((Ht, Wt), int(src_u8[0, 0]), dtype=np.uint8)

    if Ht == 1:
        ys = np.zeros((1,), dtype=np.float32)
    else:
        ys = (np.arange(Ht, dtype=np.float32) * ((Hs - 1) / float(Ht - 1))).astype(np.float32)
    if Wt == 1:
        xs = np.zeros((1,), dtype=np.float32)
    else:
        xs = (np.arange(Wt, dtype=np.float32) * ((Ws - 1) / float(Wt - 1))).astype(np.float32)

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, Hs - 1)
    x1 = np.minimum(x0 + 1, Ws - 1)

    wy = (ys - y0.astype(np.float32)).astype(np.float32)
    wx = (xs - x0.astype(np.float32)).astype(np.float32)

    s = src_u8.astype(np.float32)

    top = (1.0 - wx)[None, :] * s[y0[:, None], x0[None, :]] + wx[None, :] * s[y0[:, None], x1[None, :]]
    bot = (1.0 - wx)[None, :] * s[y1[:, None], x0[None, :]] + wx[None, :] * s[y1[:, None], x1[None, :]]
    out = (1.0 - wy)[:, None] * top + wy[:, None] * bot

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def build_patch_quality_map_14x14(
    attn_14x14: np.ndarray,
    *,
    threshold: float,
    keep_top_frac: float,
    q_low: int,
    q_high: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 14x14 patch-level quality map from attention scores."""
    if not isinstance(attn_14x14, np.ndarray):
        a = np.asarray(attn_14x14)
    else:
        a = attn_14x14

    if a.size != 14 * 14:
        raise ValueError(f"attn_14x14 must have 196 elements, got shape={a.shape}")

    a1 = a.reshape(-1).astype(np.float32)
    thr = float(threshold)
    keep = a1 >= np.float32(thr)

    patch_q = np.zeros((14 * 14,), dtype=np.uint8)
    keep_idx = np.nonzero(keep)[0]
    n_keep = int(keep_idx.size)
    if n_keep == 0:
        return keep, patch_q

    ql = int(np.clip(int(q_low), 1, 100))
    qh = int(np.clip(int(q_high), 1, 100))

    frac = float(keep_top_frac)
    if frac < 0.0:
        frac = 0.0
    elif frac > 1.0:
        frac = 1.0

    n_high = int(np.rint(frac * n_keep))
    if n_high <= 0:
        patch_q[keep_idx] = np.uint8(ql)
        return keep, patch_q
    if n_high >= n_keep:
        patch_q[keep_idx] = np.uint8(qh)
        return keep, patch_q

    kept_scores = a1[keep_idx]
    order = np.argsort(kept_scores)[::-1]
    high_idx = keep_idx[order[:n_high]]
    low_idx = keep_idx[order[n_high:]]

    patch_q[high_idx] = np.uint8(qh)
    patch_q[low_idx] = np.uint8(ql)
    return keep, patch_q


@dataclass(frozen=True)
class AttentionJPEGV2Config:
    quality: int = 100
    subsampling: str = "444"
    up420_mode: str = "2d"
    prefer_huffman_backend: str = "auto"
    use_numba: str = "auto"


class AttentionJPEGV2Codec:
    """Patchwise attention-aware JPEG codec (V2)."""

    def __init__(self, config: AttentionJPEGV2Config | None = None, **overrides: Any):
        if config is None:
            config = AttentionJPEGV2Config()
        cfg_dict = dict(config.__dict__)
        cfg_dict.update(overrides)
        self.config = AttentionJPEGV2Config(**cfg_dict)

        if self.config.use_numba == "auto":
            self.use_numba = bool(_HAS_NUMBA)
        elif self.config.use_numba == "on":
            self.use_numba = True
        elif self.config.use_numba == "off":
            self.use_numba = False
        else:
            raise ValueError(f"invalid use_numba={self.config.use_numba!r}")

        if self.config.prefer_huffman_backend == "auto":
            self.use_cyhuff = bool(_HAS_CYHUFF)
        elif self.config.prefer_huffman_backend == "cython":
            self.use_cyhuff = True
        elif self.config.prefer_huffman_backend == "python":
            self.use_cyhuff = False
        else:
            raise ValueError(f"invalid prefer_huffman_backend={self.config.prefer_huffman_backend!r}")

        self._qtbl_single: tuple[np.ndarray, np.ndarray] | None = None
        self._qtbl_cache = _QuantTableCache()

    @staticmethod
    def _call_supported(fn, *args, **kwargs):
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if not has_varkw:
                kwargs = {k: v for k, v in kwargs.items() if k in params}
        except Exception:
            pass
        return fn(*args, **kwargs)

    def _get_single_qtables(self) -> tuple[np.ndarray, np.ndarray]:
        if self._qtbl_single is None:
            self._qtbl_single = make_quant_tables(int(self.config.quality))
        return self._qtbl_single

    def make_quality_mcu_444(
            self,
            Hp: int,
            Wp: int,
            quality_mcu: np.ndarray | None,
            default_quality: int | None = None,
    ) -> np.ndarray:
        num_mcu = (int(Hp) // 8) * (int(Wp) // 8)
        if default_quality is None:
            default_quality = int(self.config.quality)
        if quality_mcu is None:
            q = _clamp_quality_to_u8(int(default_quality))
            return np.full((num_mcu,), q, dtype=np.uint8)
        return _validate_quality_mcu_444(quality_mcu, int(Hp), int(Wp))

    def blockwise_quantize_444(self, coeffs_s32, quality_mcu_u8, *, is_luma):
        return quantize_islow_blocks_blockwise_444(
            coeffs_s32, quality_mcu_u8, is_luma=is_luma, cache=self._qtbl_cache,
        )

    def blockwise_dequantize_444(self, qcoeffs_s16, quality_mcu_u8, *, is_luma):
        return dequantize_blocks_blockwise_444(
            qcoeffs_s16, quality_mcu_u8, is_luma=is_luma, cache=self._qtbl_cache,
        )

    def encode(
        self,
        rgb_u8: np.ndarray,
        quality_mcu: np.ndarray | None = None,
        *,
        attn_14x14: np.ndarray | None = None,
        threshold: float = 0.0055,
        keep_top_frac: float = 0.30,
        quality_keep_low: int = 30,
        quality_keep_high: int = 95,
        quality_degrade_blk1: int = 5,
        **kwargs: Any,
    ) -> Any:
        if attn_14x14 is not None:
            if str(self.config.subsampling) != "444":
                raise NotImplementedError("v2 patchwise encoder currently supports subsampling='444' only")

            attn = attn_14x14 if isinstance(attn_14x14, np.ndarray) else np.asarray(attn_14x14)
            if attn.size != 14 * 14:
                raise ValueError(f"attn_14x14 must have 196 elements, got shape={attn.shape}")

            keep_mask_196, patch_q_196_u8 = build_patch_quality_map_14x14(
                attn,
                threshold=float(threshold),
                keep_top_frac=float(keep_top_frac),
                q_low=int(quality_keep_low),
                q_high=int(quality_keep_high),
            )

            attn_meta = {
                "grid": 14,
                "threshold": float(threshold),
                "keep_top_frac": float(keep_top_frac),
                "quality_keep_low": int(quality_keep_low),
                "quality_keep_high": int(quality_keep_high),
                "quality_degrade_blk1": int(quality_degrade_blk1),
                "keep_mask_196": keep_mask_196,
                "patch_q_196_u8": patch_q_196_u8,
            }

            call_kwargs = dict(
                subsampling=str(self.config.subsampling),
                up420_mode=str(self.config.up420_mode),
                _HAS_NUMBA=bool(self.use_numba),
                _HAS_CYHUFF=bool(self.use_cyhuff),
                qtbl_cache=self._qtbl_cache,
                quality_degrade_blk1=int(quality_degrade_blk1),
            )
            call_kwargs.update(kwargs)
            return self._call_supported(jpeg_encode_v2_patchwise, rgb_u8, attn_meta, **call_kwargs)

        if quality_mcu is not None and str(self.config.subsampling) != "444":
            raise NotImplementedError("Block-adaptive quality_mcu is currently supported only for subsampling='444'")

        call_kwargs = dict(
            quality=int(self.config.quality),
            subsampling=str(self.config.subsampling),
            up420_mode=str(self.config.up420_mode),
            quality_mcu=quality_mcu,
            qtbl_cache=self._qtbl_cache,
        )
        if quality_mcu is None:
            qy, qc = self._get_single_qtables()
            call_kwargs["qtbl_y_u16"] = qy
            call_kwargs["qtbl_c_u16"] = qc
        call_kwargs.update(kwargs)
        return self._call_supported(jpeg_encode, rgb_u8, **call_kwargs)

    def decode(self, payload: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(payload, dict) and payload.get("kind") == "attn_jpeg_v2_patchwise":
            call_kwargs = dict(
                subsampling=str(self.config.subsampling),
                up420_mode=str(self.config.up420_mode),
                _HAS_NUMBA=bool(self.use_numba),
                _HAS_CYHUFF=bool(self.use_cyhuff),
                qtbl_cache=self._qtbl_cache,
            )
            call_kwargs.update(kwargs)
            return self._call_supported(jpeg_decode_v2_patchwise, payload, **call_kwargs)

        if isinstance(payload, dict) and ("quality_mcu_u8" in payload) and str(self.config.subsampling) != "444":
            raise NotImplementedError("Block-adaptive quality map payload is currently supported only for subsampling='444'")

        call_kwargs = dict(
            quality=int(self.config.quality),
            subsampling=str(self.config.subsampling),
            up420_mode=str(self.config.up420_mode),
            qtbl_cache=self._qtbl_cache,
        )
        if isinstance(payload, dict) and ("quality_mcu_u8" not in payload) and ("qtbl_y" not in payload or "qtbl_c" not in payload):
            qy, qc = self._get_single_qtables()
            call_kwargs["qtbl_y_u16"] = qy
            call_kwargs["qtbl_c_u16"] = qc
        call_kwargs.update(kwargs)
        return self._call_supported(jpeg_decode, payload, **call_kwargs)

    def backend_summary(self) -> str:
        huff = "cython" if self.use_cyhuff and _HAS_CYHUFF else "python"
        nb = "on" if self.use_numba and _HAS_NUMBA else "off"
        return f"AttentionJPEGV2Codec(quality={self.config.quality}, subsampling={self.config.subsampling}) | numba={nb} | huffman={huff}"


def make_jpeg_codec(
    quality: int = 100,
    subsampling: str = "444",
    up420_mode: str = "2d",
    prefer_huffman_backend: str = "auto",
    use_numba: str = "auto",
) -> AttentionJPEGV2Codec:
    return AttentionJPEGV2Codec(AttentionJPEGV2Config(
        quality=quality,
        subsampling=subsampling,
        up420_mode=up420_mode,
        prefer_huffman_backend=prefer_huffman_backend,
        use_numba=use_numba,
    ))


def jpeg_encode_v2_patchwise(
    rgb_u8: np.ndarray,
    attn_meta: dict,
    *,
    subsampling: str = "444",
    up420_mode: str = "2d",
    qtbl_cache: "_QuantTableCache | None" = None,
    **kwargs: Any,
) -> dict:
    """Encode using the v2 patchwise-entropy design."""
    if subsampling != "444":
        raise NotImplementedError("jpeg_encode_v2_patchwise currently supports subsampling='444' only")

    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"rgb_u8 must be uint8 (H,W,3), got {rgb_u8.dtype} {rgb_u8.shape}")

    keep_mask_196 = np.asarray(attn_meta.get("keep_mask_196"), dtype=np.bool_)
    patch_q_196_u8 = np.asarray(attn_meta.get("patch_q_196_u8"), dtype=np.uint8)
    if keep_mask_196.shape != (196,):
        raise ValueError(f"attn_meta.keep_mask_196 must be (196,), got {keep_mask_196.shape}")
    if patch_q_196_u8.shape != (196,):
        raise ValueError(f"attn_meta.patch_q_196_u8 must be (196,), got {patch_q_196_u8.shape}")

    H, W = rgb_u8.shape[:2]

    store_qcoeffs_debug = bool(kwargs.pop("store_qcoeffs_debug", False))
    quality_degrade_blk1 = int(kwargs.pop("quality_degrade_blk1", 5))
    quality_degrade_blk1 = int(np.clip(quality_degrade_blk1, 1, 100))

    huff_tables = _huff_build_std_tables()

    ycbcr = rgb_to_ycbcr_jpeg(rgb_u8)
    ycbcr_pad, (pad_h, pad_w) = pad_to_mcu(ycbcr, subsampling=subsampling)
    Hp, Wp = ycbcr_pad.shape[:2]

    y_edges_blk, x_edges_blk, rects = attn_patch_block_rects_14x14(Hp, Wp)
    counts = attn_patch_block_counts_from_rects(rects)

    fdct_fn = fdct_islow_blocks_fast if _HAS_NUMBA else fdct_islow_blocks

    patches: list[dict] = []
    for p in range(196):
        by0, by1, bx0, bx1 = [int(x) for x in rects[p].tolist()]
        y0, y1 = by0 * 8, by1 * 8
        x0, x1 = bx0 * 8, bx1 * 8
        ph = int(by1 - by0)
        pw = int(bx1 - bx0)

        patch_view = ycbcr_pad[y0:y1, x0:x1, :]
        if patch_view.shape[0] != ph * 8 or patch_view.shape[1] != pw * 8:
            raise RuntimeError(
                f"patch crop mismatch p={p}: view={patch_view.shape} expected={(ph*8, pw*8, 3)}"
            )

        keep = bool(keep_mask_196[p])
        q = int(patch_q_196_u8[p])

        patch_entry: dict = {
            "p": int(p),
            "rect_blk": (by0, by1, bx0, bx1),
            "pix_xyxy": (y0, y1, x0, x1),
            "ph_pw_blk": (ph, pw),
            "nblocks": int(ph * pw),
            "keep": keep,
            "q": q,
            "mode": "keep" if keep else "blk1",
        }

        if keep:
            if q <= 0:
                q = 1

            Yp_u8  = patch_view[:, :, 0]
            Cbp_u8 = patch_view[:, :, 1]
            Crp_u8 = patch_view[:, :, 2]

            Yb_u8  = split_into_blocks_8x8(Yp_u8)
            Cbb_u8 = split_into_blocks_8x8(Cbp_u8)
            Crb_u8 = split_into_blocks_8x8(Crp_u8)

            Yb_s16  = Yb_u8.astype(np.int16)  - np.int16(128)
            Cbb_s16 = Cbb_u8.astype(np.int16) - np.int16(128)
            Crb_s16 = Crb_u8.astype(np.int16) - np.int16(128)

            Yc_s32  = fdct_fn(Yb_s16)
            Cbc_s32 = fdct_fn(Cbb_s16)
            Crc_s32 = fdct_fn(Crb_s16)

            qy_u16, qc_u16 = qtbl_cache.get(q)

            Yq_s16  = quantize_islow_blocks(Yc_s32,  qy_u16)
            Cbq_s16 = quantize_islow_blocks(Cbc_s32, qc_u16)
            Crq_s16 = quantize_islow_blocks(Crc_s32, qc_u16)

            Hp_patch = int(patch_view.shape[0])
            Wp_patch = int(patch_view.shape[1])

            y_bytes,  y_bits  = huffman_encode_component_stream("Y",  Yq_s16, Cbq_s16, Crq_s16, Hp_patch, Wp_patch, "444", huff_tables)
            cb_bytes, cb_bits = huffman_encode_component_stream("Cb", Yq_s16, Cbq_s16, Crq_s16, Hp_patch, Wp_patch, "444", huff_tables)
            cr_bytes, cr_bits = huffman_encode_component_stream("Cr", Yq_s16, Cbq_s16, Crq_s16, Hp_patch, Wp_patch, "444", huff_tables)

            patch_entry["streams"] = {
                "Y":  {"bytes": y_bytes,  "bits": int(y_bits)},
                "Cb": {"bytes": cb_bytes, "bits": int(cb_bits)},
                "Cr": {"bytes": cr_bytes, "bits": int(cr_bits)},
            }

            if store_qcoeffs_debug:
                patch_entry["qcoeffs_y"]    = Yq_s16.tobytes(order="C")
                patch_entry["qcoeffs_cb"]   = Cbq_s16.tobytes(order="C")
                patch_entry["qcoeffs_cr"]   = Crq_s16.tobytes(order="C")
                patch_entry["qcoeffs_shape"] = (int(Yq_s16.shape[0]), 8, 8)

        else:
            Yp_u8  = patch_view[:, :, 0]
            Cbp_u8 = patch_view[:, :, 1]
            Crp_u8 = patch_view[:, :, 2]

            Y8_u8  = pool_patch_plane_to_8x8_u8(Yp_u8,  ph, pw)
            Cb8_u8 = pool_patch_plane_to_8x8_u8(Cbp_u8, ph, pw)
            Cr8_u8 = pool_patch_plane_to_8x8_u8(Crp_u8, ph, pw)

            Yb_u8  = split_into_blocks_8x8(Y8_u8)
            Cbb_u8 = split_into_blocks_8x8(Cb8_u8)
            Crb_u8 = split_into_blocks_8x8(Cr8_u8)

            Yb_s16  = Yb_u8.astype(np.int16)  - np.int16(128)
            Cbb_s16 = Cbb_u8.astype(np.int16) - np.int16(128)
            Crb_s16 = Crb_u8.astype(np.int16) - np.int16(128)

            Yc_s32  = fdct_fn(Yb_s16)
            Cbc_s32 = fdct_fn(Cbb_s16)
            Crc_s32 = fdct_fn(Crb_s16)

            qy_u16, qc_u16 = qtbl_cache.get(quality_degrade_blk1)

            Yq_s16  = quantize_islow_blocks(Yc_s32,  qy_u16)
            Cbq_s16 = quantize_islow_blocks(Cbc_s32, qc_u16)
            Crq_s16 = quantize_islow_blocks(Crc_s32, qc_u16)

            y_bytes,  y_bits  = huffman_encode_component_stream("Y",  Yq_s16, Cbq_s16, Crq_s16, 8, 8, "444", huff_tables)
            cb_bytes, cb_bits = huffman_encode_component_stream("Cb", Yq_s16, Cbq_s16, Crq_s16, 8, 8, "444", huff_tables)
            cr_bytes, cr_bits = huffman_encode_component_stream("Cr", Yq_s16, Cbq_s16, Crq_s16, 8, 8, "444", huff_tables)

            patch_entry["q_codec"] = int(quality_degrade_blk1)
            patch_entry["streams"] = {
                "Y":  {"bytes": y_bytes,  "bits": int(y_bits)},
                "Cb": {"bytes": cb_bytes, "bits": int(cb_bits)},
                "Cr": {"bytes": cr_bytes, "bits": int(cr_bits)},
            }

            if store_qcoeffs_debug:
                patch_entry["pooled_y8"]     = Y8_u8.tobytes(order="C")
                patch_entry["pooled_cb8"]    = Cb8_u8.tobytes(order="C")
                patch_entry["pooled_cr8"]    = Cr8_u8.tobytes(order="C")
                patch_entry["qcoeffs_y"]     = Yq_s16.tobytes(order="C")
                patch_entry["qcoeffs_cb"]    = Cbq_s16.tobytes(order="C")
                patch_entry["qcoeffs_cr"]    = Crq_s16.tobytes(order="C")
                patch_entry["qcoeffs_shape"] = (int(Yq_s16.shape[0]), 8, 8)

        patches.append(patch_entry)

    payload: dict = {
        "kind": "attn_jpeg_v2_patchwise",
        "subsampling": str(subsampling),
        "up420_mode": str(up420_mode),
        "orig_hw": (int(H), int(W)),
        "pad_hw": (int(Hp), int(Wp)),
        "pad_hw_added": (int(pad_h), int(pad_w)),
        "attn_v2": {
            "grid": int(attn_meta.get("grid", 14)),
            "threshold": float(attn_meta.get("threshold", 0.0)),
            "keep_top_frac": float(attn_meta.get("keep_top_frac", 0.0)),
            "quality_keep_low": int(attn_meta.get("quality_keep_low", 0)),
            "quality_keep_high": int(attn_meta.get("quality_keep_high", 0)),
            "keep_mask_196": keep_mask_196,
            "patch_q_196_u8": patch_q_196_u8,
            "mapping_v2": {
                "Hp": int(Hp), "Wp": int(Wp),
                "Bh": int(Hp // 8), "Bw": int(Wp // 8),
            },
            "y_edges_blk": y_edges_blk,
            "x_edges_blk": x_edges_blk,
            "patch_block_rects": rects,
            "patch_block_counts": counts,
        },
        "patches": patches,
    }

    for pe in patches:
        if "streams" not in pe:
            raise RuntimeError(f"patch missing streams: p={pe.get('p')} keep={pe.get('keep')}")

    total_blocks = int((Hp // 8) * (Wp // 8))
    if int(np.sum(counts)) != total_blocks:
        raise RuntimeError(f"patch partition mismatch: sum(counts)={int(np.sum(counts))} vs total_blocks={total_blocks}")

    return payload


def jpeg_decode_v2_patchwise(
    payload: dict,
    *,
    subsampling: str = "444",
    up420_mode: str = "2d",
    qtbl_cache: "_QuantTableCache | None" = None,
    patch_decode_fail: "np.ndarray | None" = None,
    **kwargs: Any,
) -> np.ndarray:
    """Decode a v2 patchwise payload back to RGB uint8."""
    if not isinstance(payload, dict) or payload.get("kind") != "attn_jpeg_v2_patchwise":
        raise ValueError("payload is not a v2 patchwise payload")
    if subsampling != "444":
        raise NotImplementedError("jpeg_decode_v2_patchwise currently supports subsampling='444' only")

    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    H, W = [int(x) for x in payload.get("orig_hw", (0, 0))]
    Hp, Wp = [int(x) for x in payload.get("pad_hw", (0, 0))]
    if H <= 0 or W <= 0 or Hp <= 0 or Wp <= 0:
        raise ValueError(f"invalid geometry in payload: orig_hw={(H, W)} pad_hw={(Hp, Wp)}")

    patches = payload.get("patches", None)
    if not isinstance(patches, list) or len(patches) != 196:
        raise ValueError("payload['patches'] must be a list of 196 patch entries")

    keep_block_q: dict = payload.get("keep_block_q", {})

    ycbcr_pad = np.empty((Hp, Wp, 3), dtype=np.uint8)
    ycbcr_pad[:, :, 0] = np.uint8(128)
    ycbcr_pad[:, :, 1] = np.uint8(128)
    ycbcr_pad[:, :, 2] = np.uint8(128)

    idct_fn = idct_islow_blocks_fast if _HAS_NUMBA else idct_islow_blocks
    huff_tables = _huff_build_std_tables()

    keep_meta = []
    Yck, Cbck, Crck = [], [], []

    for pe in patches:
        if not pe.get("keep") or pe.get("mode", "keep") != "keep":
            continue
        if "streams" not in pe:
            raise RuntimeError(f"keep patch missing streams: p={pe.get('p')}")

        y0, y1, x0, x1 = [int(v) for v in pe["pix_xyxy"]]
        ph, pw = [int(v) for v in pe["ph_pw_blk"]]
        Hp_p, Wp_p = ph * 8, pw * 8
        q = max(1, int(pe.get("q", 1)))

        qy_u16, qc_u16 = qtbl_cache.get(q)
        st = pe["streams"]
        y_cnt, cb_cnt, cr_cnt = _expected_block_counts(Hp_p, Wp_p, "444")
        Yq  = _coef_buf((y_cnt,  8, 8))
        Cbq = _coef_buf((cb_cnt, 8, 8))
        Crq = _coef_buf((cr_cnt, 8, 8))

        fail_y  = huffman_decode_component_stream_into_blocks("Y",  st["Y"]["bytes"],  int(st["Y"]["bits"]),  Hp_p, Wp_p, "444", huff_tables, Yq, Cbq, Crq)
        fail_cb = huffman_decode_component_stream_into_blocks("Cb", st["Cb"]["bytes"], int(st["Cb"]["bits"]), Hp_p, Wp_p, "444", huff_tables, Yq, Cbq, Crq)
        fail_cr = huffman_decode_component_stream_into_blocks("Cr", st["Cr"]["bytes"], int(st["Cr"]["bits"]), Hp_p, Wp_p, "444", huff_tables, Yq, Cbq, Crq)

        p_idx = int(pe.get("p", -1))
        if patch_decode_fail is not None:
            patch_decode_fail[p_idx] = fail_y or fail_cb or fail_cr
        if p_idx in keep_block_q:
            q_mcu = np.asarray(keep_block_q[p_idx], dtype=np.uint8).reshape(-1)
            Yc  = dequantize_blocks_blockwise_444(Yq,  q_mcu, is_luma=True,  cache=qtbl_cache).astype(np.int32)
            Cbc = dequantize_blocks_blockwise_444(Cbq, q_mcu, is_luma=False, cache=qtbl_cache).astype(np.int32)
            Crc = dequantize_blocks_blockwise_444(Crq, q_mcu, is_luma=False, cache=qtbl_cache).astype(np.int32)
        else:
            Yc  = dequantize_blocks(Yq,  qy_u16).astype(np.int32)
            Cbc = dequantize_blocks(Cbq, qc_u16).astype(np.int32)
            Crc = dequantize_blocks(Crq, qc_u16).astype(np.int32)

        keep_meta.append((Yc, Cbc, Crc, y0, y1, x0, x1, Hp_p, Wp_p))
        Yck.append(Yc); Cbck.append(Cbc); Crck.append(Crc)

    if keep_meta:
        Yb_all  = idct_fn(np.concatenate(Yck,  axis=0))
        Cbb_all = idct_fn(np.concatenate(Cbck, axis=0))
        Crb_all = idct_fn(np.concatenate(Crck, axis=0))
        off = 0
        for Yc, Cbc, Crc, y0, y1, x0, x1, Hp_p, Wp_p in keep_meta:
            n = Yc.shape[0]
            Yp  = merge_blocks_8x8(Yb_all[off:off+n],  Hp_p, Wp_p)
            Cbp = merge_blocks_8x8(Cbb_all[off:off+n], Hp_p, Wp_p)
            Crp = merge_blocks_8x8(Crb_all[off:off+n], Hp_p, Wp_p)
            off += n
            ycbcr_pad[y0:y1, x0:x1, 0] = inv_level_shift_s16_to_u8(Yp.astype(np.int16))
            ycbcr_pad[y0:y1, x0:x1, 1] = inv_level_shift_s16_to_u8(Cbp.astype(np.int16))
            ycbcr_pad[y0:y1, x0:x1, 2] = inv_level_shift_s16_to_u8(Crp.astype(np.int16))

    deg_meta = []
    Ycd, Cbcd, Crcd = [], [], []

    for pe in patches:
        if pe.get("keep") or pe.get("mode", "blk1") != "blk1":
            continue
        if "streams" not in pe:
            raise RuntimeError(f"degrade patch missing streams: p={pe.get('p')}")

        y0, y1, x0, x1 = [int(v) for v in pe["pix_xyxy"]]
        ph, pw = [int(v) for v in pe["ph_pw_blk"]]
        Hp_p, Wp_p = ph * 8, pw * 8
        q_codec = int(np.clip(int(pe.get("q_codec", 5)), 1, 100))
        qy_u16, qc_u16 = qtbl_cache.get(q_codec)

        st = pe["streams"]
        Yq  = _coef_buf((1, 8, 8))
        Cbq = _coef_buf((1, 8, 8))
        Crq = _coef_buf((1, 8, 8))

        fail_y  = huffman_decode_component_stream_into_blocks("Y",  st["Y"]["bytes"],  int(st["Y"]["bits"]),  8, 8, "444", huff_tables, Yq, Cbq, Crq)
        fail_cb = huffman_decode_component_stream_into_blocks("Cb", st["Cb"]["bytes"], int(st["Cb"]["bits"]), 8, 8, "444", huff_tables, Yq, Cbq, Crq)
        fail_cr = huffman_decode_component_stream_into_blocks("Cr", st["Cr"]["bytes"], int(st["Cr"]["bits"]), 8, 8, "444", huff_tables, Yq, Cbq, Crq)
        if patch_decode_fail is not None:
            patch_decode_fail[int(pe.get("p", -1))] = fail_y or fail_cb or fail_cr

        Yc  = dequantize_blocks(Yq,  qy_u16).astype(np.int32)
        Cbc = dequantize_blocks(Cbq, qc_u16).astype(np.int32)
        Crc = dequantize_blocks(Crq, qc_u16).astype(np.int32)

        deg_meta.append((y0, y1, x0, x1, Hp_p, Wp_p))
        Ycd.append(Yc); Cbcd.append(Cbc); Crcd.append(Crc)

    if deg_meta:
        Ybd  = idct_fn(np.concatenate(Ycd,  axis=0))
        Cbbd = idct_fn(np.concatenate(Cbcd, axis=0))
        Crbd = idct_fn(np.concatenate(Crcd, axis=0))
        for i, (y0, y1, x0, x1, Hp_p, Wp_p) in enumerate(deg_meta):
            Y8  = inv_level_shift_s16_to_u8(merge_blocks_8x8(Ybd[i:i+1],  8, 8).astype(np.int16))
            Cb8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(Cbbd[i:i+1], 8, 8).astype(np.int16))
            Cr8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(Crbd[i:i+1], 8, 8).astype(np.int16))
            patch_u8 = np.empty((Hp_p, Wp_p, 3), dtype=np.uint8)
            patch_u8[:, :, 0] = resize_bilinear_u8(Y8,  Hp_p, Wp_p)
            patch_u8[:, :, 1] = resize_bilinear_u8(Cb8, Hp_p, Wp_p)
            patch_u8[:, :, 2] = resize_bilinear_u8(Cr8, Hp_p, Wp_p)
            ycbcr_pad[y0:y1, x0:x1, :] = patch_u8

    rgb_pad = ycbcr_to_rgb_jpeg(ycbcr_pad)
    return rgb_pad[:H, :W, :].astype(np.uint8)


def jpeg_decode_v2_patchwise_partial(
    payload: dict,
    patch_indices,
    recon_rgb: np.ndarray,
    *,
    subsampling: str = "444",
    qtbl_cache: "_QuantTableCache | None" = None,
    patch_decode_fail: "np.ndarray | None" = None,
) -> np.ndarray:
    """Decodes only the patches in `patch_indices` and overwrites only those positions in a copy of `recon_rgb`."""
    if subsampling != "444":
        raise NotImplementedError("jpeg_decode_v2_patchwise_partial currently supports subsampling='444' only")
    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    H, W = [int(x) for x in payload.get("orig_hw", (0, 0))]
    patches = payload["patches"]
    keep_block_q: dict = payload.get("keep_block_q", {})
    idct_fn = idct_islow_blocks_fast if _HAS_NUMBA else idct_islow_blocks
    huff_tables = _huff_build_std_tables()

    out = recon_rgb.copy()

    for p in patch_indices:
        p = int(p)
        pe = patches[p]
        y0, y1, x0, x1 = [int(v) for v in pe["pix_xyxy"]]
        ph, pw = [int(v) for v in pe["ph_pw_blk"]]
        Hp_p, Wp_p = ph * 8, pw * 8
        st = pe["streams"]

        if pe.get("keep") and pe.get("mode", "keep") == "keep":
            q = max(1, int(pe.get("q", 1)))
            qy_u16, qc_u16 = qtbl_cache.get(q)
            y_cnt, cb_cnt, cr_cnt = _expected_block_counts(Hp_p, Wp_p, "444")
            Yq  = _coef_buf((y_cnt,  8, 8))
            Cbq = _coef_buf((cb_cnt, 8, 8))
            Crq = _coef_buf((cr_cnt, 8, 8))

            fail_y  = huffman_decode_component_stream_into_blocks("Y",  st["Y"]["bytes"],  int(st["Y"]["bits"]),  Hp_p, Wp_p, "444", huff_tables, Yq, Cbq, Crq)
            fail_cb = huffman_decode_component_stream_into_blocks("Cb", st["Cb"]["bytes"], int(st["Cb"]["bits"]), Hp_p, Wp_p, "444", huff_tables, Yq, Cbq, Crq)
            fail_cr = huffman_decode_component_stream_into_blocks("Cr", st["Cr"]["bytes"], int(st["Cr"]["bits"]), Hp_p, Wp_p, "444", huff_tables, Yq, Cbq, Crq)
            if patch_decode_fail is not None:
                patch_decode_fail[p] = fail_y or fail_cb or fail_cr

            if p in keep_block_q:
                q_mcu = np.asarray(keep_block_q[p], dtype=np.uint8).reshape(-1)
                Yc  = dequantize_blocks_blockwise_444(Yq,  q_mcu, is_luma=True,  cache=qtbl_cache).astype(np.int32)
                Cbc = dequantize_blocks_blockwise_444(Cbq, q_mcu, is_luma=False, cache=qtbl_cache).astype(np.int32)
                Crc = dequantize_blocks_blockwise_444(Crq, q_mcu, is_luma=False, cache=qtbl_cache).astype(np.int32)
            else:
                Yc  = dequantize_blocks(Yq,  qy_u16).astype(np.int32)
                Cbc = dequantize_blocks(Cbq, qc_u16).astype(np.int32)
                Crc = dequantize_blocks(Crq, qc_u16).astype(np.int32)

            Yp  = merge_blocks_8x8(idct_fn(Yc),  Hp_p, Wp_p)
            Cbp = merge_blocks_8x8(idct_fn(Cbc), Hp_p, Wp_p)
            Crp = merge_blocks_8x8(idct_fn(Crc), Hp_p, Wp_p)
            ycbcr_patch = np.stack([
                inv_level_shift_s16_to_u8(Yp.astype(np.int16)),
                inv_level_shift_s16_to_u8(Cbp.astype(np.int16)),
                inv_level_shift_s16_to_u8(Crp.astype(np.int16)),
            ], axis=-1)
        else:
            q_codec = int(np.clip(int(pe.get("q_codec", 5)), 1, 100))
            qy_u16, qc_u16 = qtbl_cache.get(q_codec)
            Yq  = _coef_buf((1, 8, 8))
            Cbq = _coef_buf((1, 8, 8))
            Crq = _coef_buf((1, 8, 8))

            fail_y  = huffman_decode_component_stream_into_blocks("Y",  st["Y"]["bytes"],  int(st["Y"]["bits"]),  8, 8, "444", huff_tables, Yq, Cbq, Crq)
            fail_cb = huffman_decode_component_stream_into_blocks("Cb", st["Cb"]["bytes"], int(st["Cb"]["bits"]), 8, 8, "444", huff_tables, Yq, Cbq, Crq)
            fail_cr = huffman_decode_component_stream_into_blocks("Cr", st["Cr"]["bytes"], int(st["Cr"]["bits"]), 8, 8, "444", huff_tables, Yq, Cbq, Crq)
            if patch_decode_fail is not None:
                patch_decode_fail[p] = fail_y or fail_cb or fail_cr

            Yc  = dequantize_blocks(Yq,  qy_u16).astype(np.int32)
            Cbc = dequantize_blocks(Cbq, qc_u16).astype(np.int32)
            Crc = dequantize_blocks(Crq, qc_u16).astype(np.int32)

            Y8  = inv_level_shift_s16_to_u8(merge_blocks_8x8(idct_fn(Yc),  8, 8).astype(np.int16))
            Cb8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(idct_fn(Cbc), 8, 8).astype(np.int16))
            Cr8 = inv_level_shift_s16_to_u8(merge_blocks_8x8(idct_fn(Crc), 8, 8).astype(np.int16))
            ycbcr_patch = np.empty((Hp_p, Wp_p, 3), dtype=np.uint8)
            ycbcr_patch[:, :, 0] = resize_bilinear_u8(Y8,  Hp_p, Wp_p)
            ycbcr_patch[:, :, 1] = resize_bilinear_u8(Cb8, Hp_p, Wp_p)
            ycbcr_patch[:, :, 2] = resize_bilinear_u8(Cr8, Hp_p, Wp_p)

        rgb_patch = ycbcr_to_rgb_jpeg(ycbcr_patch)
        y1c, x1c = min(y1, H), min(x1, W)
        out[y0:y1c, x0:x1c, :] = rgb_patch[:y1c - y0, :x1c - x0, :]

    return out


def jpeg_encode(
        rgb_u8: np.ndarray,
        *,
        quality: int = 100,
        subsampling: str = "444",
        up420_mode: str = "2d",
        include_tables_in_payload: bool = False,
        quality_mcu: np.ndarray | None = None,
        qtbl_cache: _QuantTableCache | None = None,
) -> dict:
    """Encode RGB uint8 image into a payload with optional per-MCU quality map."""
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"rgb_u8 must be uint8 (H, W, 3), got {rgb_u8.dtype} {rgb_u8.shape}")

    if subsampling != "444":
        raise NotImplementedError(f"Attention JPEG currently supports subsampling='444' only. Got: {subsampling}")

    H, W = rgb_u8.shape[:2]

    ycbcr_u8 = rgb_to_ycbcr_jpeg(rgb_u8)
    ycbcr_pad, (pad_h, pad_w) = pad_to_mcu(ycbcr_u8, subsampling=str(subsampling))
    Hp, Wp = ycbcr_pad.shape[:2]

    q_mcu_u8 = None if quality_mcu is None else _validate_quality_mcu_444(quality_mcu, Hp, Wp)
    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    Y  = ycbcr_pad[..., 0]
    Cb = ycbcr_pad[..., 1]
    Cr = ycbcr_pad[..., 2]

    Cb_sub, Cr_sub = subsample_chroma(Cb, Cr, subsampling=str(subsampling))

    Y_ls  = level_shift_u8_to_s16(Y)
    Cb_ls = level_shift_u8_to_s16(Cb_sub)
    Cr_ls = level_shift_u8_to_s16(Cr_sub)

    Y_blocks  = split_into_blocks_8x8(Y_ls)
    Cb_blocks = split_into_blocks_8x8(Cb_ls)
    Cr_blocks = split_into_blocks_8x8(Cr_ls)

    if _HAS_NUMBA:
        Y_dct  = fdct_islow_blocks_fast(Y_blocks)
        Cb_dct = fdct_islow_blocks_fast(Cb_blocks)
        Cr_dct = fdct_islow_blocks_fast(Cr_blocks)
    else:
        Y_dct  = fdct_islow_blocks(Y_blocks)
        Cb_dct = fdct_islow_blocks(Cb_blocks)
        Cr_dct = fdct_islow_blocks(Cr_blocks)

    if q_mcu_u8 is None or include_tables_in_payload:
        qtbl_y, qtbl_c = make_quant_tables(int(quality))
    else:
        qtbl_y = qtbl_c = None

    if q_mcu_u8 is None:
        Y_q  = quantize_islow_blocks(Y_dct,  qtbl_y)
        Cb_q = quantize_islow_blocks(Cb_dct, qtbl_c)
        Cr_q = quantize_islow_blocks(Cr_dct, qtbl_c)
    else:
        Y_q  = quantize_islow_blocks_blockwise_444(Y_dct,  q_mcu_u8, is_luma=True,  cache=qtbl_cache)
        Cb_q = quantize_islow_blocks_blockwise_444(Cb_dct, q_mcu_u8, is_luma=False, cache=qtbl_cache)
        Cr_q = quantize_islow_blocks_blockwise_444(Cr_dct, q_mcu_u8, is_luma=False, cache=qtbl_cache)

    huff_tables = _huff_build_std_tables()
    y_bytes,  y_bits  = huffman_encode_component_stream("Y",  Y_q, Cb_q, Cr_q, Hp, Wp, str(subsampling), huff_tables)
    cb_bytes, cb_bits = huffman_encode_component_stream("Cb", Y_q, Cb_q, Cr_q, Hp, Wp, str(subsampling), huff_tables)
    cr_bytes, cr_bits = huffman_encode_component_stream("Cr", Y_q, Cb_q, Cr_q, Hp, Wp, str(subsampling), huff_tables)

    payload = {
        "streams": {
            "Y":  {"bytes": y_bytes,  "bits": int(y_bits)},
            "Cb": {"bytes": cb_bytes, "bits": int(cb_bits)},
            "Cr": {"bytes": cr_bytes, "bits": int(cr_bits)},
        },
        "subsampling": str(subsampling),
        "quality":     int(quality),
        "up420_mode":  str(up420_mode),
        "orig_hw":     (int(H),    int(W)),
        "pad_hw":      (int(Hp),   int(Wp)),
        "pad":         (int(pad_h), int(pad_w)),
        "huff_backend": huffman_backend_info(),
    }

    if include_tables_in_payload:
        payload["qtbl_y"] = np.array(qtbl_y, copy=True)
        payload["qtbl_c"] = np.array(qtbl_c, copy=True)
    if q_mcu_u8 is not None:
        payload["quality_mcu_u8"] = q_mcu_u8

    return payload


def jpeg_decode(payload: dict, qtbl_cache: _QuantTableCache | None = None) -> np.ndarray:
    """Decode an AttentionJPEGV2 payload back to RGB uint8."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")

    streams     = payload["streams"]
    subsampling = str(payload["subsampling"])
    up420_mode  = str(payload.get("up420_mode", "2d"))
    H, W   = payload["orig_hw"]
    Hp, Wp = payload["pad_hw"]
    pad_h, pad_w = payload["pad"]

    q_mcu_u8 = payload.get("quality_mcu_u8", None)
    if qtbl_cache is None:
        qtbl_cache = _QuantTableCache()

    if q_mcu_u8 is not None:
        if subsampling != "444":
            raise NotImplementedError("quality_mcu_u8 is currently supported only for subsampling='444'")
        q_mcu_u8 = _validate_quality_mcu_444(q_mcu_u8, Hp, Wp)

    if q_mcu_u8 is None:
        if "qtbl_y" in payload and "qtbl_c" in payload:
            qtbl_y = payload["qtbl_y"].astype(np.uint16, copy=False)
            qtbl_c = payload["qtbl_c"].astype(np.uint16, copy=False)
        else:
            qtbl_y, qtbl_c = make_quant_tables(int(payload["quality"]))
    else:
        qtbl_y = qtbl_c = None

    huff_tables = _huff_build_std_tables()
    y_cnt, cb_cnt, cr_cnt = _expected_block_counts(int(Hp), int(Wp), subsampling)
    Y_q2  = _coef_buf((y_cnt,  8, 8))
    Cb_q2 = _coef_buf((cb_cnt, 8, 8))
    Cr_q2 = _coef_buf((cr_cnt, 8, 8))

    huffman_decode_component_stream_into_blocks("Y",  streams["Y"]["bytes"],  int(streams["Y"]["bits"]),  int(Hp), int(Wp), subsampling, huff_tables, Y_q2, Cb_q2, Cr_q2)
    huffman_decode_component_stream_into_blocks("Cb", streams["Cb"]["bytes"], int(streams["Cb"]["bits"]), int(Hp), int(Wp), subsampling, huff_tables, Y_q2, Cb_q2, Cr_q2)
    huffman_decode_component_stream_into_blocks("Cr", streams["Cr"]["bytes"], int(streams["Cr"]["bits"]), int(Hp), int(Wp), subsampling, huff_tables, Y_q2, Cb_q2, Cr_q2)

    if q_mcu_u8 is None:
        Y_deq  = dequantize_blocks(Y_q2,  qtbl_y)
        Cb_deq = dequantize_blocks(Cb_q2, qtbl_c)
        Cr_deq = dequantize_blocks(Cr_q2, qtbl_c)
    else:
        Y_deq  = dequantize_blocks_blockwise_444(Y_q2,  q_mcu_u8, is_luma=True,  cache=qtbl_cache)
        Cb_deq = dequantize_blocks_blockwise_444(Cb_q2, q_mcu_u8, is_luma=False, cache=qtbl_cache)
        Cr_deq = dequantize_blocks_blockwise_444(Cr_q2, q_mcu_u8, is_luma=False, cache=qtbl_cache)

    if _HAS_NUMBA:
        Y_idct  = idct_islow_blocks_fast(Y_deq)
        Cb_idct = idct_islow_blocks_fast(Cb_deq)
        Cr_idct = idct_islow_blocks_fast(Cr_deq)
    else:
        Y_idct  = idct_islow_blocks(Y_deq)
        Cb_idct = idct_islow_blocks(Cb_deq)
        Cr_idct = idct_islow_blocks(Cr_deq)

    Y_merge = merge_blocks_8x8(Y_idct, int(Hp), int(Wp)).astype(np.int16)
    if subsampling == "444":
        Hc, Wc = int(Hp), int(Wp)
    elif subsampling == "422":
        Hc, Wc = int(Hp), int(Wp) // 2
    elif subsampling == "420":
        Hc, Wc = int(Hp) // 2, int(Wp) // 2
    else:
        raise ValueError(f"Unsupported subsampling: {subsampling}")

    Cb_merge = merge_blocks_8x8(Cb_idct, Hc, Wc).astype(np.int16)
    Cr_merge = merge_blocks_8x8(Cr_idct, Hc, Wc).astype(np.int16)

    Y_post  = inv_level_shift_s16_to_u8(Y_merge)
    Cb_post = inv_level_shift_s16_to_u8(Cb_merge)
    Cr_post = inv_level_shift_s16_to_u8(Cr_merge)

    Cb_full, Cr_full = upsample_chroma(Cb_post, Cr_post, subsampling=subsampling, target_hw=(int(Hp), int(Wp)), up420_mode=up420_mode)

    ycbcr_rec = np.stack([Y_post, Cb_full, Cr_full], axis=-1)
    if pad_h > 0:
        ycbcr_rec = ycbcr_rec[:-int(pad_h), :, :]
    if pad_w > 0:
        ycbcr_rec = ycbcr_rec[:, :-int(pad_w), :]

    rgb_u8 = ycbcr_to_rgb_jpeg(ycbcr_rec)
    return rgb_u8[:int(H), :int(W), :]
