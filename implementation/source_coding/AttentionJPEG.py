"""JPEG codec with a block-wise quality map.

Input: image, quality map.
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


def _clamp_quality_to_u8(q: int) -> np.uint8:
    qi = int(q)
    if qi < 1: qi = 1
    elif qi > 100: qi = 100
    return np.uint8(qi)

if _HAS_NUMBA:
    from implementation.source_coding.MyJPEG import fdct_islow_blocks_fast, idct_islow_blocks_fast


def _validate_quality_mcu_444(quality_mcu: np.ndarray, Hp: int, Wp: int) -> np.ndarray:
    """Validate MCU-quality map for subsampling='444'."""
    q = np.asarray(quality_mcu)
    if q.ndim != 1:
        raise ValueError(f"quality_mcu must be 1D, got shape={q.shape}")
    num_mcu = (int(Hp) // 8) * (int(Wp) // 8)
    if q.shape[0] != num_mcu:
        raise ValueError(f"quality_mcu length mismatch: got {q.shape[0]} expected {num_mcu}")

    if q.dtype != np.uint8:
        q = np.clip(q.astype(np.int32), 1, 100).astype(np.uint8)
    else:
        q = np.clip(q, np.uint8(1), np.uint8(100)).astype(np.uint8)

    return np.ascontiguousarray(q)


class _QuantTableCache:
    """On-demand quant table cache keyed by quality in [1..100]."""

    def __init__(self):
        self._y: dict[int, np.ndarray] = {}
        self._c: dict[int, np.ndarray] = {}

    def get(self, q: int) -> tuple[np.ndarray, np.ndarray]:
        qi = int(_clamp_quality_to_u8(int(q)))
        ty = self._y.get(qi)
        tc = self._c.get(qi)
        if ty is None or tc is None:
            ty, tc = make_quant_tables(qi)
            self._y[qi] = ty
            self._c[qi] = tc
        return ty, tc


def quantize_islow_blocks_blockwise_444(
        coeffs_s32: np.ndarray,
        quality_mcu_u8: np.ndarray,
        *,
        is_luma: bool,
        cache: _QuantTableCache | None = None,
) -> np.ndarray:
    """Block-adaptive quantization for subsampling='444'."""
    if coeffs_s32.dtype != np.int32 or coeffs_s32.ndim != 3 or coeffs_s32.shape[1:] != (8, 8):
        raise ValueError(f"coeffs_s32 must be int32 (N, 8, 8), got {coeffs_s32.dtype} {coeffs_s32.shape}")

    qmap = quality_mcu_u8
    if not isinstance(qmap, np.ndarray):
        qmap = np.asarray(qmap)
    if qmap.dtype != np.uint8 or qmap.ndim != 1:
        raise ValueError(f"quality_mcu_u8 must be uint8 (N,), got {qmap.dtype} {getattr(qmap, 'shape', None)}")
    if qmap.shape[0] != coeffs_s32.shape[0]:
        raise ValueError(f"quality map length mismatch: {qmap.shape[0]} vs blocks {coeffs_s32.shape[0]}")
    if not qmap.flags['C_CONTIGUOUS']:
        qmap = np.ascontiguousarray(qmap)

    out = np.empty(coeffs_s32.shape, dtype=np.int16)
    if cache is None:
        cache = _QuantTableCache()

    for qq_u8 in np.unique(qmap):
        idx = np.where(qmap == qq_u8)[0]
        if idx.size == 0:
            continue
        qy, qc = cache.get(int(qq_u8))
        qtbl = qy if is_luma else qc
        out[idx] = quantize_islow_blocks(coeffs_s32[idx], qtbl)

    return out


def dequantize_blocks_blockwise_444(
        qcoeffs_s16: np.ndarray,
        quality_mcu_u8: np.ndarray,
        *,
        is_luma: bool,
        cache: _QuantTableCache | None = None,
) -> np.ndarray:
    """Block-adaptive dequantization for subsampling='444'."""
    if qcoeffs_s16.dtype != np.int16 or qcoeffs_s16.ndim != 3 or qcoeffs_s16.shape[1:] != (8, 8):
        raise ValueError(f"qcoeffs_s16 must be int16 (N, 8, 8), got {qcoeffs_s16.dtype} {qcoeffs_s16.shape}")

    qmap = quality_mcu_u8
    if not isinstance(qmap, np.ndarray):
        qmap = np.asarray(qmap)
    if qmap.dtype != np.uint8 or qmap.ndim != 1:
        raise ValueError(f"quality_mcu_u8 must be uint8 (N,), got {qmap.dtype} {getattr(qmap, 'shape', None)}")
    if qmap.shape[0] != qcoeffs_s16.shape[0]:
        raise ValueError(f"quality map length mismatch: {qmap.shape[0]} vs blocks {qcoeffs_s16.shape[0]}")
    if not qmap.flags['C_CONTIGUOUS']:
        qmap = np.ascontiguousarray(qmap)

    out = np.empty(qcoeffs_s16.shape, dtype=np.int32)
    if cache is None:
        cache = _QuantTableCache()

    for qq_u8 in np.unique(qmap):
        idx = np.where(qmap == qq_u8)[0]
        if idx.size == 0:
            continue
        qy, qc = cache.get(int(qq_u8))
        qtbl = qy if is_luma else qc
        out[idx] = dequantize_blocks(qcoeffs_s16[idx], qtbl)

    return out


@dataclass(frozen=True)
class AttentionJPEGConfig:
    quality: int = 100
    subsampling: str = "444"
    up420_mode: str = "2d"
    prefer_huffman_backend: str = "auto"
    use_numba: str = "auto"


class AttentionJPEGCodec:
    """Block-adaptive JPEG codec that accepts a per-MCU quality map."""

    def __init__(self, config: AttentionJPEGConfig | None = None, **overrides: Any):
        if config is None:
            config = AttentionJPEGConfig()
        cfg_dict = dict(config.__dict__)
        cfg_dict.update(overrides)
        self.config = AttentionJPEGConfig(**cfg_dict)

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

    def encode(self, rgb_u8: np.ndarray, quality_mcu: np.ndarray | None = None, **kwargs: Any) -> Any:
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
        return f"AttentionJPEGCodec(quality={self.config.quality}, subsampling={self.config.subsampling}) | numba={nb} | huffman={huff}"


def make_jpeg_codec(
    quality: int = 100,
    subsampling: str = "444",
    up420_mode: str = "2d",
    prefer_huffman_backend: str = "auto",
    use_numba: str = "auto",
) -> AttentionJPEGCodec:
    return AttentionJPEGCodec(AttentionJPEGConfig(
        quality=quality,
        subsampling=subsampling,
        up420_mode=up420_mode,
        prefer_huffman_backend=prefer_huffman_backend,
        use_numba=use_numba,
    ))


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
    """Decode an AttentionJPEG payload back to RGB uint8."""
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
    Y_q2  = np.empty((y_cnt,  8, 8), dtype=np.int16)
    Cb_q2 = np.empty((cb_cnt, 8, 8), dtype=np.int16)
    Cr_q2 = np.empty((cr_cnt, 8, 8), dtype=np.int16)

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

    Y_merge  = merge_blocks_8x8(Y_idct,  int(Hp), int(Wp)).astype(np.int16)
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
    rgb_u8 = rgb_u8[:int(H), :int(W), :]

    return rgb_u8
