"""Baseline JPEG encoder and decoder (color conversion, DCT, quantization, Huffman coding).

Input: image, JPEG quality.
Output: JPEG bitstream and decoded image.
"""
import os
os.environ.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
os.environ.setdefault("KMP_WARNINGS", "0")
os.environ.setdefault("KMP_SETTINGS", "0")

try:
    from numba import njit, prange  # type: ignore
    _HAS_NUMBA = True
except Exception:
    njit = None  # type: ignore
    prange = range  # type: ignore
    _HAS_NUMBA = False

import numpy as np


from dataclasses import dataclass
from typing import Any
import inspect


@dataclass(frozen=True)
class JPEGConfig:
    quality: int = 100
    subsampling: str = "444"
    up420_mode: str = "2d"
    prefer_huffman_backend: str = "auto"
    use_numba: str = "auto"


class JPEGCodec:
    """Reusable JPEG (baseline) encoder/decoder wrapper."""

    def __init__(self, config: JPEGConfig | None = None, **overrides: Any):
        if config is None:
            config = JPEGConfig()
        cfg_dict = dict(config.__dict__)
        cfg_dict.update(overrides)
        self.config = JPEGConfig(**cfg_dict)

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

        self.qtbl_y_u16, self.qtbl_c_u16 = make_quant_tables(int(self.config.quality))

    @staticmethod
    def _call_supported(fn, *args, **kwargs):
        """Call `fn` with only the keyword arguments it accepts."""
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            kwargs = {k: v for k, v in kwargs.items() if k in params}
        except Exception:
            pass
        return fn(*args, **kwargs)
    def encode(self, rgb_u8: np.ndarray, **kwargs: Any) -> Any:
        """Encode an RGB uint8 image to a payload."""
        fn = globals().get("jpeg_encode", None)
        if fn is None:
            raise RuntimeError(
                "jpeg_encode(...) function was not found in this module. "
                "Please ensure your pipeline exposes a top-level jpeg_encode(rgb_u8, ...) function."
            )

        call_kwargs = dict(
            quality=int(self.config.quality),
            subsampling=str(self.config.subsampling),
            up420_mode=str(self.config.up420_mode),
            _HAS_NUMBA=bool(self.use_numba),
            _HAS_CYHUFF=bool(self.use_cyhuff),
            qtbl_y_u16=self.qtbl_y_u16,
            qtbl_c_u16=self.qtbl_c_u16,
        )
        call_kwargs.update(kwargs)
        return self._call_supported(fn, rgb_u8, **call_kwargs)

    def decode(self, payload: Any, **kwargs: Any) -> np.ndarray:
        """Decode a payload back to an RGB uint8 image."""
        fn = globals().get("jpeg_decode", None)
        if fn is None:
            raise RuntimeError(
                "jpeg_decode(...) function was not found in this module. "
                "Please ensure your pipeline exposes a top-level jpeg_decode(payload, ...) function."
            )

        call_kwargs = dict(
            subsampling=str(self.config.subsampling),
            up420_mode=str(self.config.up420_mode),
            _HAS_NUMBA=bool(self.use_numba),
            _HAS_CYHUFF=bool(self.use_cyhuff),
            qtbl_y_u16=self.qtbl_y_u16,
            qtbl_c_u16=self.qtbl_c_u16,
        )
        call_kwargs.update(kwargs)
        return self._call_supported(fn, payload, **call_kwargs)

    def backend_summary(self) -> str:
        """Human-readable backend status for this instance."""
        huff = "cython" if self.use_cyhuff and _HAS_CYHUFF else "python"
        nb = "on" if self.use_numba and _HAS_NUMBA else "off"
        return f"JPEGCodec(quality={self.config.quality}, subsampling={self.config.subsampling}) | numba={nb} | huffman={huff}"


def make_jpeg_codec(
    quality: int = 100,
    subsampling: str = "444",
    up420_mode: str = "2d",
    prefer_huffman_backend: str = "auto",
    use_numba: str = "auto",
) -> JPEGCodec:
    """Convenience factory."""
    return JPEGCodec(
        JPEGConfig(
            quality=quality,
            subsampling=subsampling,
            up420_mode=up420_mode,
            prefer_huffman_backend=prefer_huffman_backend,
            use_numba=use_numba,
        )
    )


_JPEG_CC_SCALEBITS = 16
_JPEG_CC_ONE_HALF = 1 << (_JPEG_CC_SCALEBITS - 1)


_JPEG_FWD_Y_R  = 19595
_JPEG_FWD_Y_G  = 38470
_JPEG_FWD_Y_B  = 7471

_JPEG_FWD_CB_R = -11059
_JPEG_FWD_CB_G = -21709
_JPEG_FWD_CB_B = 32768

_JPEG_FWD_CR_R = 32768
_JPEG_FWD_CR_G = -27439
_JPEG_FWD_CR_B = -5329


_JPEG_INV_CR_R = 91881
_JPEG_INV_CB_G = -22554
_JPEG_INV_CR_G = -46802
_JPEG_INV_CB_B = 116130


def _jpeg_descale(x: np.ndarray | int, scale_bits: int = _JPEG_CC_SCALEBITS) -> np.ndarray:
    """DESCALE used in libjpeg: (x + ONE_HALF) >> SCALEBITS."""
    if scale_bits == _JPEG_CC_SCALEBITS:
        return (x + _JPEG_CC_ONE_HALF) >> _JPEG_CC_SCALEBITS
    one_half = 1 << (scale_bits - 1)
    return (x + one_half) >> scale_bits


def rgb_to_ycbcr_jpeg(rgb_u8: np.ndarray) -> np.ndarray:
    """RGB(uint8) -> YCbCr(uint8) using JPEG/libjpeg-style fixed-point conversion."""
    if rgb_u8.dtype != np.uint8:
        raise TypeError(f"rgb_u8 must be uint8, got {rgb_u8.dtype}")
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"rgb_u8 must have shape (H, W, 3), got {rgb_u8.shape}")

    r = rgb_u8[..., 0].astype(np.int32)
    g = rgb_u8[..., 1].astype(np.int32)
    b = rgb_u8[..., 2].astype(np.int32)

    y  = _jpeg_descale(_JPEG_FWD_Y_R  * r + _JPEG_FWD_Y_G  * g + _JPEG_FWD_Y_B  * b)
    cb = _jpeg_descale(_JPEG_FWD_CB_R * r + _JPEG_FWD_CB_G * g + _JPEG_FWD_CB_B * b) + 128
    cr = _jpeg_descale(_JPEG_FWD_CR_R * r + _JPEG_FWD_CR_G * g + _JPEG_FWD_CR_B * b) + 128

    y  = np.clip(y,  0, 255).astype(np.uint8)
    cb = np.clip(cb, 0, 255).astype(np.uint8)
    cr = np.clip(cr, 0, 255).astype(np.uint8)

    return np.stack([y, cb, cr], axis=-1)


def ycbcr_to_rgb_jpeg(ycbcr_u8: np.ndarray) -> np.ndarray:
    """YCbCr(uint8) -> RGB(uint8) using JPEG/libjpeg-style fixed-point conversion."""
    if ycbcr_u8.dtype != np.uint8:
        raise TypeError(f"ycbcr_u8 must be uint8, got {ycbcr_u8.dtype}")
    if ycbcr_u8.ndim != 3 or ycbcr_u8.shape[2] != 3:
        raise ValueError(f"ycbcr_u8 must have shape (H, W, 3), got {ycbcr_u8.shape}")

    y  = ycbcr_u8[..., 0].astype(np.int32)
    cb = ycbcr_u8[..., 1].astype(np.int32) - 128
    cr = ycbcr_u8[..., 2].astype(np.int32) - 128

    r = y + _jpeg_descale(_JPEG_INV_CR_R * cr)
    g = y + _jpeg_descale(_JPEG_INV_CB_G * cb + _JPEG_INV_CR_G * cr)
    b = y + _jpeg_descale(_JPEG_INV_CB_B * cb)

    r = np.clip(r, 0, 255).astype(np.uint8)
    g = np.clip(g, 0, 255).astype(np.uint8)
    b = np.clip(b, 0, 255).astype(np.uint8)

    return np.stack([r, g, b], axis=-1)


def _mcu_hw(subsampling: str) -> tuple[int, int]:
    if subsampling == "444":
        return (8, 8)
    if subsampling == "422":
        return (8, 16)
    if subsampling == "420":
        return (16, 16)
    raise ValueError(f"Unsupported subsampling: {subsampling}")


def pad_to_mcu(ycbcr_u8: np.ndarray, subsampling: str = "444") -> tuple[np.ndarray, tuple[int, int]]:
    """Pad YCbCr image to MCU multiple using edge replication."""
    if ycbcr_u8.dtype != np.uint8 or ycbcr_u8.ndim != 3 or ycbcr_u8.shape[2] != 3:
        raise ValueError(f"ycbcr_u8 must be uint8 (H, W, 3), got {ycbcr_u8.dtype} {ycbcr_u8.shape}")

    H, W = ycbcr_u8.shape[:2]
    mcu_h, mcu_w = _mcu_hw(subsampling)

    Hp = ((H + mcu_h - 1) // mcu_h) * mcu_h
    Wp = ((W + mcu_w - 1) // mcu_w) * mcu_w
    pad_h = Hp - H
    pad_w = Wp - W

    if pad_h == 0 and pad_w == 0:
        return ycbcr_u8, (0, 0)

    ycbcr_pad = np.pad(
        ycbcr_u8,
        pad_width=((0, pad_h), (0, pad_w), (0, 0)),
        mode="edge",
    )
    return ycbcr_pad.astype(np.uint8), (pad_h, pad_w)


def subsample_chroma(Cb_u8: np.ndarray, Cr_u8: np.ndarray, subsampling: str = "444") -> tuple[np.ndarray, np.ndarray]:
    """Chroma subsampling on already MCU-padded planes."""
    if Cb_u8.dtype != np.uint8 or Cr_u8.dtype != np.uint8:
        raise TypeError("Cb/Cr must be uint8")
    if Cb_u8.shape != Cr_u8.shape:
        raise ValueError("Cb and Cr must have same shape")

    if subsampling == "444":
        return Cb_u8, Cr_u8

    H, W = Cb_u8.shape
    if subsampling == "422":
        if W % 2 != 0:
            raise ValueError("For 4:2:2, width must be even after padding")
        a_cb = Cb_u8[:, 0::2].astype(np.int32)
        b_cb = Cb_u8[:, 1::2].astype(np.int32)
        a_cr = Cr_u8[:, 0::2].astype(np.int32)
        b_cr = Cr_u8[:, 1::2].astype(np.int32)
        Cb_sub = ((a_cb + b_cb + 1) >> 1).astype(np.uint8)
        Cr_sub = ((a_cr + b_cr + 1) >> 1).astype(np.uint8)
        return Cb_sub, Cr_sub

    if subsampling == "420":
        if (W % 2) != 0 or (H % 2) != 0:
            raise ValueError("For 4:2:0, height and width must be even after padding")
        cb = Cb_u8.astype(np.int32)
        cr = Cr_u8.astype(np.int32)

        cb00 = cb[0::2, 0::2]
        cb01 = cb[0::2, 1::2]
        cb10 = cb[1::2, 0::2]
        cb11 = cb[1::2, 1::2]
        cr00 = cr[0::2, 0::2]
        cr01 = cr[0::2, 1::2]
        cr10 = cr[1::2, 0::2]
        cr11 = cr[1::2, 1::2]

        Cb_sub = ((cb00 + cb01 + cb10 + cb11 + 2) >> 2).astype(np.uint8)
        Cr_sub = ((cr00 + cr01 + cr10 + cr11 + 2) >> 2).astype(np.uint8)
        return Cb_sub, Cr_sub

    raise ValueError(f"Unsupported subsampling: {subsampling}")


def _upsample_h2_fancy(src_u8: np.ndarray) -> np.ndarray:
    if src_u8.dtype != np.uint8:
        raise TypeError("src_u8 must be uint8")
    H, W = src_u8.shape
    if W == 0:
        return src_u8.copy()

    s = src_u8.astype(np.int32)
    out = np.empty((H, W * 2), dtype=np.uint8)


    s_left = np.empty_like(s)
    s_right = np.empty_like(s)
    s_left[:, 0] = s[:, 0]
    s_left[:, 1:] = s[:, :-1]
    s_right[:, :-1] = s[:, 1:]
    s_right[:, -1] = s[:, -1]

    bias_even = 2
    bias_odd = 1

    even_vals = (3 * s + s_left + bias_even) >> 2
    odd_vals = (3 * s + s_right + bias_odd) >> 2

    out[:, 0::2] = np.clip(even_vals, 0, 255).astype(np.uint8)
    out[:, 1::2] = np.clip(odd_vals, 0, 255).astype(np.uint8)
    return out


def _upsample_v2_fancy(src_u8: np.ndarray) -> np.ndarray:
    if src_u8.dtype != np.uint8:
        raise TypeError("src_u8 must be uint8")
    H, W = src_u8.shape
    if H == 0:
        return src_u8.copy()

    s = src_u8.astype(np.int32)
    out = np.empty((H * 2, W), dtype=np.uint8)


    s_up = np.empty_like(s)
    s_dn = np.empty_like(s)
    s_up[0, :] = s[0, :]
    s_up[1:, :] = s[:-1, :]
    s_dn[:-1, :] = s[1:, :]
    s_dn[-1, :] = s[-1, :]

    bias_even = 2
    bias_odd = 1

    even_rows = (3 * s + s_up + bias_even) >> 2
    odd_rows = (3 * s + s_dn + bias_odd) >> 2

    out[0::2, :] = np.clip(even_rows, 0, 255).astype(np.uint8)
    out[1::2, :] = np.clip(odd_rows, 0, 255).astype(np.uint8)
    return out


def _upsample_h2v2_fancy(src_u8: np.ndarray) -> np.ndarray:
    """Fancy upsampling for 4:2:0 (h2v2) in a symmetric libjpeg-style triangle kernel."""
    if src_u8.dtype != np.uint8:
        raise TypeError("src_u8 must be uint8")
    Hs, Ws = src_u8.shape
    if Hs == 0 or Ws == 0:
        return np.zeros((Hs * 2, Ws * 2), dtype=np.uint8)

    s = src_u8.astype(np.int32)

    i = np.arange(Hs)
    j = np.arange(Ws)
    i_up = np.maximum(i - 1, 0)
    i_dn = np.minimum(i + 1, Hs - 1)
    j_lt = np.maximum(j - 1, 0)
    j_rt = np.minimum(j + 1, Ws - 1)

    c00 = s[np.ix_(i, j)]
    cup = s[np.ix_(i_up, j)]
    cdn = s[np.ix_(i_dn, j)]
    clt = s[np.ix_(i, j_lt)]
    crt = s[np.ix_(i, j_rt)]

    cuplt = s[np.ix_(i_up, j_lt)]
    cuprt = s[np.ix_(i_up, j_rt)]
    cdnlt = s[np.ix_(i_dn, j_lt)]
    cdnrt = s[np.ix_(i_dn, j_rt)]

    out = np.empty((Hs * 2, Ws * 2), dtype=np.uint8)

    yy = np.arange(Hs * 2)[:, None]
    xx = np.arange(Ws * 2)[None, :]
    bias = np.where(((yy ^ xx) & 1) == 0, 8, 7).astype(np.int32)

    tl = (9 * c00 + 3 * clt + 3 * cup + 1 * cuplt)
    tr = (9 * c00 + 3 * crt + 3 * cup + 1 * cuprt)
    bl = (9 * c00 + 3 * clt + 3 * cdn + 1 * cdnlt)
    br = (9 * c00 + 3 * crt + 3 * cdn + 1 * cdnrt)

    out[0::2, 0::2] = np.clip(((tl + bias[0::2, 0::2]) >> 4), 0, 255).astype(np.uint8)
    out[0::2, 1::2] = np.clip(((tr + bias[0::2, 1::2]) >> 4), 0, 255).astype(np.uint8)
    out[1::2, 0::2] = np.clip(((bl + bias[1::2, 0::2]) >> 4), 0, 255).astype(np.uint8)
    out[1::2, 1::2] = np.clip(((br + bias[1::2, 1::2]) >> 4), 0, 255).astype(np.uint8)

    return out


def _upsample_h2v2_fancy_separable(src_u8: np.ndarray) -> np.ndarray:
    """Separable fancy upsampling for 4:2:0 (h2v2)."""
    if src_u8.dtype != np.uint8:
        raise TypeError("src_u8 must be uint8")
    if src_u8.ndim != 2:
        raise ValueError("src_u8 must be 2D")

    tmp = _upsample_h2_fancy(src_u8)
    out = _upsample_v2_fancy(tmp)
    return out


def upsample_chroma(Cb_sub_u8: np.ndarray, Cr_sub_u8: np.ndarray, subsampling: str, target_hw: tuple[int, int], up420_mode: str = "2d") -> tuple[np.ndarray, np.ndarray]:
    """Upsample subsampled chroma planes back to full luma resolution."""
    Ht, Wt = target_hw

    if subsampling == "444":
        if Cb_sub_u8.shape != (Ht, Wt):
            raise ValueError("444 expects chroma already at full resolution")
        return Cb_sub_u8, Cr_sub_u8

    if subsampling == "422":
        if Cb_sub_u8.shape[0] != Ht or Cb_sub_u8.shape[1] * 2 != Wt:
            raise ValueError(f"422 chroma shape mismatch: {Cb_sub_u8.shape} vs target {(Ht, Wt)}")
        Cb_full = _upsample_h2_fancy(Cb_sub_u8)
        Cr_full = _upsample_h2_fancy(Cr_sub_u8)
        return Cb_full, Cr_full

    if subsampling == "420":
        if Cb_sub_u8.shape[0] * 2 != Ht or Cb_sub_u8.shape[1] * 2 != Wt:
            raise ValueError(f"420 chroma shape mismatch: {Cb_sub_u8.shape} vs target {(Ht, Wt)}")
        if up420_mode == "2d":
            Cb_full = _upsample_h2v2_fancy(Cb_sub_u8)
            Cr_full = _upsample_h2v2_fancy(Cr_sub_u8)
        elif up420_mode == "sep":
            Cb_full = _upsample_h2v2_fancy_separable(Cb_sub_u8)
            Cr_full = _upsample_h2v2_fancy_separable(Cr_sub_u8)
        else:
            raise ValueError(f"Unsupported up420_mode: {up420_mode}")
        return Cb_full, Cr_full

    raise ValueError(f"Unsupported subsampling: {subsampling}")


def level_shift_u8_to_s16(plane_u8: np.ndarray) -> np.ndarray:
    """Forward level shift: uint8 [0..255] -> int16 [-128..127]."""
    if plane_u8.dtype != np.uint8 or plane_u8.ndim != 2:
        raise ValueError(f"plane_u8 must be uint8 2D, got {plane_u8.dtype} {plane_u8.shape}")
    return plane_u8.astype(np.int16) - np.int16(128)


def inv_level_shift_s16_to_u8(plane_s16:np.ndarray) -> np.ndarray:
    """Inverse level shift: int16 (typically [-128..127]) -> uint8 [0..255] with clamp."""
    if plane_s16.dtype != np.int16 or plane_s16.ndim != 2:
        raise ValueError(f"plane_s16 must be int16 2D, got {plane_s16.dtype} {plane_s16.shape}")
    out = plane_s16.astype(np.int16) + np.int16(128)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def split_into_blocks_8x8(plane_u8: np.ndarray) -> np.ndarray:
    """Split a 2D plane into (num_blocks, 8, 8) blocks in raster order."""
    if plane_u8.ndim != 2:
        raise ValueError("plane_u8 must be 2D")
    H, W = plane_u8.shape
    if (H % 8) != 0 or (W % 8) != 0:
        raise ValueError(f"plane size must be multiple of 8, got {(H, W)}")
    bh = H // 8
    bw = W // 8
    return plane_u8.reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(bh * bw, 8, 8)


def merge_blocks_8x8(blocks: np.ndarray, H: int, W: int) -> np.ndarray:
    """Merge (num_blocks, 8, 8) back to (H, W)."""
    if blocks.ndim != 3 or blocks.shape[1:] != (8, 8):
        raise ValueError("blocks must have shape (N, 8, 8)")
    if (H % 8) != 0 or (W % 8) != 0:
        raise ValueError("H, W must be multiples of 8")
    bh = H // 8
    bw = W // 8
    if blocks.shape[0] != bh * bw:
        raise ValueError(f"block count mismatch: {blocks.shape[0]} vs {bh*bw}")
    return blocks.reshape(bh, bw, 8, 8).transpose(0, 2, 1, 3).reshape(H, W)


_DCTSIZE = 8
_DCTSIZE2 = 64

_JPEG_DCT_CONST_BITS = 13
_JPEG_DCT_PASS1_BITS = 2

_FIX_0_298631336 = np.int32(2446)
_FIX_0_390180644 = np.int32(3196)
_FIX_0_541196100 = np.int32(4433)
_FIX_0_765366865 = np.int32(6270)
_FIX_0_899976223 = np.int32(7373)
_FIX_1_175875602 = np.int32(9633)
_FIX_1_501321110 = np.int32(12299)
_FIX_1_847759065 = np.int32(15137)
_FIX_1_961570560 = np.int32(16069)
_FIX_2_053119869 = np.int32(16819)
_FIX_2_562915447 = np.int32(20995)
_FIX_3_072711026 = np.int32(25172)


def _dct_descale(x: np.ndarray | int, n: int) -> np.ndarray:
    """libjpeg DESCALE: (x + ONE_HALF) >> n."""
    if n <= 0:
        return x
    one_half = np.int32(1 << (n - 1))
    return (x + one_half) >> n

if _HAS_NUMBA:
    @njit(cache=True)
    def _dct_descale_i32(x: np.int32, n: int) -> np.int32:
        """Scalar DESCALE for Numba (int32)."""
        if n <= 0:
            return x
        one_half = np.int32(1 << (n - 1))
        return (x + one_half) >> n


def fdct_islow_blocks(blocks_s16: np.ndarray) -> np.ndarray:
    """Forward DCT (ISLOW) for many blocks."""
    if blocks_s16.dtype != np.int16 or blocks_s16.ndim != 3 or blocks_s16.shape[1:] != (8, 8):
        raise ValueError(f"blocks_s16 must be int16 (N, 8, 8), got {blocks_s16.dtype} {blocks_s16.shape}")

    N = blocks_s16.shape[0]
    out = np.empty((N, 8, 8), dtype=np.int32)

    for bi in range(N):
        data = blocks_s16[bi].astype(np.int32).copy()

        for r in range(8):
            d0 = data[r, 0]
            d1 = data[r, 1]
            d2 = data[r, 2]
            d3 = data[r, 3]
            d4 = data[r, 4]
            d5 = data[r, 5]
            d6 = data[r, 6]
            d7 = data[r, 7]

            tmp0 = d0 + d7
            tmp7 = d0 - d7
            tmp1 = d1 + d6
            tmp6 = d1 - d6
            tmp2 = d2 + d5
            tmp5 = d2 - d5
            tmp3 = d3 + d4
            tmp4 = d3 - d4

            tmp10 = tmp0 + tmp3
            tmp13 = tmp0 - tmp3
            tmp11 = tmp1 + tmp2
            tmp12 = tmp1 - tmp2

            data[r, 0] = (tmp10 + tmp11) << _JPEG_DCT_PASS1_BITS
            data[r, 4] = (tmp10 - tmp11) << _JPEG_DCT_PASS1_BITS

            z1 = (tmp12 + tmp13) * _FIX_0_541196100
            data[r, 2] = _dct_descale(z1 + tmp13 * _FIX_0_765366865, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            data[r, 6] = _dct_descale(z1 + tmp12 * (-_FIX_1_847759065), _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)

            z1 = tmp4 + tmp7
            z2 = tmp5 + tmp6
            z3 = tmp4 + tmp6
            z4 = tmp5 + tmp7

            z5 = (z3 + z4) * _FIX_1_175875602
            tmp4p = tmp4 * _FIX_0_298631336
            tmp5p = tmp5 * _FIX_2_053119869
            tmp6p = tmp6 * _FIX_3_072711026
            tmp7p = tmp7 * _FIX_1_501321110

            z1p = z1 * (-_FIX_0_899976223)
            z2p = z2 * (-_FIX_2_562915447)
            z3p = z3 * (-_FIX_1_961570560) + z5
            z4p = z4 * (-_FIX_0_390180644) + z5

            data[r, 7] = _dct_descale(tmp4p + z1p + z3p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            data[r, 5] = _dct_descale(tmp5p + z2p + z4p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            data[r, 3] = _dct_descale(tmp6p + z2p + z3p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            data[r, 1] = _dct_descale(tmp7p + z1p + z4p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)

        for c in range(8):
            d0 = data[0, c]
            d1 = data[1, c]
            d2 = data[2, c]
            d3 = data[3, c]
            d4 = data[4, c]
            d5 = data[5, c]
            d6 = data[6, c]
            d7 = data[7, c]

            tmp0 = d0 + d7
            tmp7 = d0 - d7
            tmp1 = d1 + d6
            tmp6 = d1 - d6
            tmp2 = d2 + d5
            tmp5 = d2 - d5
            tmp3 = d3 + d4
            tmp4 = d3 - d4

            tmp10 = tmp0 + tmp3
            tmp13 = tmp0 - tmp3
            tmp11 = tmp1 + tmp2
            tmp12 = tmp1 - tmp2

            data[0, c] = _dct_descale(tmp10 + tmp11, _JPEG_DCT_PASS1_BITS)
            data[4, c] = _dct_descale(tmp10 - tmp11, _JPEG_DCT_PASS1_BITS)

            z1 = (tmp12 + tmp13) * _FIX_0_541196100
            data[2, c] = _dct_descale(z1 + tmp13 * _FIX_0_765366865, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
            data[6, c] = _dct_descale(z1 + tmp12 * (-_FIX_1_847759065), _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)

            z1 = tmp4 + tmp7
            z2 = tmp5 + tmp6
            z3 = tmp4 + tmp6
            z4 = tmp5 + tmp7

            z5 = (z3 + z4) * _FIX_1_175875602
            tmp4p = tmp4 * _FIX_0_298631336
            tmp5p = tmp5 * _FIX_2_053119869
            tmp6p = tmp6 * _FIX_3_072711026
            tmp7p = tmp7 * _FIX_1_501321110

            z1p = z1 * (-_FIX_0_899976223)
            z2p = z2 * (-_FIX_2_562915447)
            z3p = z3 * (-_FIX_1_961570560) + z5
            z4p = z4 * (-_FIX_0_390180644) + z5

            data[7, c] = _dct_descale(tmp4p + z1p + z3p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
            data[5, c] = _dct_descale(tmp5p + z2p + z4p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
            data[3, c] = _dct_descale(tmp6p + z2p + z3p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
            data[1, c] = _dct_descale(tmp7p + z1p + z4p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)

        out[bi] = data

    return out


if _HAS_NUMBA:
    @njit(cache=True, parallel=True)
    def _fdct_islow_blocks_nb(blocks_s16: np.ndarray) -> np.ndarray:
        N = blocks_s16.shape[0]
        out = np.empty((N, 8, 8), dtype=np.int32)

        for bi in prange(N):
            data = np.empty((8, 8), dtype=np.int32)
            for rr in range(8):
                for cc in range(8):
                    data[rr, cc] = np.int32(blocks_s16[bi, rr, cc])

            for r in range(8):
                d0 = data[r, 0]
                d1 = data[r, 1]
                d2 = data[r, 2]
                d3 = data[r, 3]
                d4 = data[r, 4]
                d5 = data[r, 5]
                d6 = data[r, 6]
                d7 = data[r, 7]

                tmp0 = d0 + d7
                tmp7 = d0 - d7
                tmp1 = d1 + d6
                tmp6 = d1 - d6
                tmp2 = d2 + d5
                tmp5 = d2 - d5
                tmp3 = d3 + d4
                tmp4 = d3 - d4

                tmp10 = tmp0 + tmp3
                tmp13 = tmp0 - tmp3
                tmp11 = tmp1 + tmp2
                tmp12 = tmp1 - tmp2

                data[r, 0] = (tmp10 + tmp11) << _JPEG_DCT_PASS1_BITS
                data[r, 4] = (tmp10 - tmp11) << _JPEG_DCT_PASS1_BITS

                z1 = (tmp12 + tmp13) * _FIX_0_541196100
                data[r, 2] = _dct_descale_i32(z1 + tmp13 * _FIX_0_765366865, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                data[r, 6] = _dct_descale_i32(z1 + tmp12 * (-_FIX_1_847759065), _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)

                z1 = tmp4 + tmp7
                z2 = tmp5 + tmp6
                z3 = tmp4 + tmp6
                z4 = tmp5 + tmp7

                z5 = (z3 + z4) * _FIX_1_175875602
                tmp4p = tmp4 * _FIX_0_298631336
                tmp5p = tmp5 * _FIX_2_053119869
                tmp6p = tmp6 * _FIX_3_072711026
                tmp7p = tmp7 * _FIX_1_501321110

                z1p = z1 * (-_FIX_0_899976223)
                z2p = z2 * (-_FIX_2_562915447)
                z3p = z3 * (-_FIX_1_961570560) + z5
                z4p = z4 * (-_FIX_0_390180644) + z5

                data[r, 7] = _dct_descale_i32(tmp4p + z1p + z3p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                data[r, 5] = _dct_descale_i32(tmp5p + z2p + z4p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                data[r, 3] = _dct_descale_i32(tmp6p + z2p + z3p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                data[r, 1] = _dct_descale_i32(tmp7p + z1p + z4p, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)

            for c in range(8):
                d0 = data[0, c]
                d1 = data[1, c]
                d2 = data[2, c]
                d3 = data[3, c]
                d4 = data[4, c]
                d5 = data[5, c]
                d6 = data[6, c]
                d7 = data[7, c]

                tmp0 = d0 + d7
                tmp7 = d0 - d7
                tmp1 = d1 + d6
                tmp6 = d1 - d6
                tmp2 = d2 + d5
                tmp5 = d2 - d5
                tmp3 = d3 + d4
                tmp4 = d3 - d4

                tmp10 = tmp0 + tmp3
                tmp13 = tmp0 - tmp3
                tmp11 = tmp1 + tmp2
                tmp12 = tmp1 - tmp2

                data[0, c] = _dct_descale_i32(tmp10 + tmp11, _JPEG_DCT_PASS1_BITS)
                data[4, c] = _dct_descale_i32(tmp10 - tmp11, _JPEG_DCT_PASS1_BITS)

                z1 = (tmp12 + tmp13) * _FIX_0_541196100
                data[2, c] = _dct_descale_i32(z1 + tmp13 * _FIX_0_765366865, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
                data[6, c] = _dct_descale_i32(z1 + tmp12 * (-_FIX_1_847759065), _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)

                z1 = tmp4 + tmp7
                z2 = tmp5 + tmp6
                z3 = tmp4 + tmp6
                z4 = tmp5 + tmp7

                z5 = (z3 + z4) * _FIX_1_175875602
                tmp4p = tmp4 * _FIX_0_298631336
                tmp5p = tmp5 * _FIX_2_053119869
                tmp6p = tmp6 * _FIX_3_072711026
                tmp7p = tmp7 * _FIX_1_501321110

                z1p = z1 * (-_FIX_0_899976223)
                z2p = z2 * (-_FIX_2_562915447)
                z3p = z3 * (-_FIX_1_961570560) + z5
                z4p = z4 * (-_FIX_0_390180644) + z5

                data[7, c] = _dct_descale_i32(tmp4p + z1p + z3p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
                data[5, c] = _dct_descale_i32(tmp5p + z2p + z4p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
                data[3, c] = _dct_descale_i32(tmp6p + z2p + z3p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)
                data[1, c] = _dct_descale_i32(tmp7p + z1p + z4p, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS)

            out[bi, :, :] = data

        return out

    def fdct_islow_blocks_fast(blocks_s16: np.ndarray) -> np.ndarray:
        """Deterministic accelerated wrapper (bit-identical to fdct_islow_blocks)."""
        if blocks_s16.dtype != np.int16 or blocks_s16.ndim != 3 or blocks_s16.shape[1:] != (8, 8):
            raise ValueError(f"blocks_s16 must be int16 (N, 8, 8), got {blocks_s16.dtype} {blocks_s16.shape}")
        b = np.ascontiguousarray(blocks_s16)
        return _fdct_islow_blocks_nb(b)
else:
    fdct_islow_blocks_fast = fdct_islow_blocks


def idct_islow_blocks(coeffs_s32: np.ndarray) -> np.ndarray:
    """Inverse DCT (ISLOW) for many blocks (NO dequant, NO clamp, NO +128)."""
    if coeffs_s32.dtype != np.int32 or coeffs_s32.ndim != 3 or coeffs_s32.shape[1:] != (8, 8):
        raise ValueError(f"coeffs_s32 must be int32 (N, 8, 8), got {coeffs_s32.dtype} {coeffs_s32.shape}")

    N = coeffs_s32.shape[0]
    out = np.empty((N, 8, 8), dtype=np.int16)

    for bi in range(N):
        inp = coeffs_s32[bi]
        workspace = np.empty((8, 8), dtype=np.int32)

        for c in range(8):
            z2 = inp[2, c]
            z3 = inp[6, c]
            z1 = (z2 + z3) * _FIX_0_541196100
            tmp2 = z1 + z3 * (-_FIX_1_847759065)
            tmp3 = z1 + z2 * _FIX_0_765366865

            z2 = inp[0, c]
            z3 = inp[4, c]
            tmp0 = (z2 + z3) << _JPEG_DCT_CONST_BITS
            tmp1 = (z2 - z3) << _JPEG_DCT_CONST_BITS

            tmp10 = tmp0 + tmp3
            tmp13 = tmp0 - tmp3
            tmp11 = tmp1 + tmp2
            tmp12 = tmp1 - tmp2

            tmp0o = inp[7, c]
            tmp1o = inp[5, c]
            tmp2o = inp[3, c]
            tmp3o = inp[1, c]

            z1 = tmp0o + tmp3o
            z2 = tmp1o + tmp2o
            z3 = tmp0o + tmp2o
            z4 = tmp1o + tmp3o
            z5 = (z3 + z4) * _FIX_1_175875602

            tmp0o = tmp0o * _FIX_0_298631336
            tmp1o = tmp1o * _FIX_2_053119869
            tmp2o = tmp2o * _FIX_3_072711026
            tmp3o = tmp3o * _FIX_1_501321110

            z1 = z1 * (-_FIX_0_899976223)
            z2 = z2 * (-_FIX_2_562915447)
            z3 = z3 * (-_FIX_1_961570560)
            z4 = z4 * (-_FIX_0_390180644)
            z3 += z5
            z4 += z5

            tmp0o += z1 + z3
            tmp1o += z2 + z4
            tmp2o += z2 + z3
            tmp3o += z1 + z4

            workspace[0, c] = _dct_descale(tmp10 + tmp3o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[7, c] = _dct_descale(tmp10 - tmp3o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[1, c] = _dct_descale(tmp11 + tmp2o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[6, c] = _dct_descale(tmp11 - tmp2o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[2, c] = _dct_descale(tmp12 + tmp1o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[5, c] = _dct_descale(tmp12 - tmp1o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[3, c] = _dct_descale(tmp13 + tmp0o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
            workspace[4, c] = _dct_descale(tmp13 - tmp0o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)

        row_out = np.empty((8, 8), dtype=np.int32)
        for r in range(8):
            wsp = workspace[r, :]

            z2 = wsp[2]
            z3 = wsp[6]
            z1 = (z2 + z3) * _FIX_0_541196100
            tmp2 = z1 + z3 * (-_FIX_1_847759065)
            tmp3 = z1 + z2 * _FIX_0_765366865

            tmp0 = (wsp[0] + wsp[4]) << _JPEG_DCT_CONST_BITS
            tmp1 = (wsp[0] - wsp[4]) << _JPEG_DCT_CONST_BITS

            tmp10 = tmp0 + tmp3
            tmp13 = tmp0 - tmp3
            tmp11 = tmp1 + tmp2
            tmp12 = tmp1 - tmp2

            tmp0o = wsp[7]
            tmp1o = wsp[5]
            tmp2o = wsp[3]
            tmp3o = wsp[1]

            z1 = tmp0o + tmp3o
            z2 = tmp1o + tmp2o
            z3 = tmp0o + tmp2o
            z4 = tmp1o + tmp3o
            z5 = (z3 + z4) * _FIX_1_175875602

            tmp0o = tmp0o * _FIX_0_298631336
            tmp1o = tmp1o * _FIX_2_053119869
            tmp2o = tmp2o * _FIX_3_072711026
            tmp3o = tmp3o * _FIX_1_501321110

            z1 = z1 * (-_FIX_0_899976223)
            z2 = z2 * (-_FIX_2_562915447)
            z3 = z3 * (-_FIX_1_961570560)
            z4 = z4 * (-_FIX_0_390180644)
            z3 += z5
            z4 += z5

            tmp0o += z1 + z3
            tmp1o += z2 + z4
            tmp2o += z2 + z3
            tmp3o += z1 + z4

            row_out[r, 0] = _dct_descale(tmp10 + tmp3o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 7] = _dct_descale(tmp10 - tmp3o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 1] = _dct_descale(tmp11 + tmp2o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 6] = _dct_descale(tmp11 - tmp2o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 2] = _dct_descale(tmp12 + tmp1o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 5] = _dct_descale(tmp12 - tmp1o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 3] = _dct_descale(tmp13 + tmp0o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
            row_out[r, 4] = _dct_descale(tmp13 - tmp0o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)

        out[bi] = np.clip(row_out, -32768, 32767).astype(np.int16)

    return out


if _HAS_NUMBA:
    @njit(cache=True, parallel=True)
    def _idct_islow_blocks_nb(coeffs_s32: np.ndarray) -> np.ndarray:
        N = coeffs_s32.shape[0]
        out = np.empty((N, 8, 8), dtype=np.int16)

        for bi in prange(N):
            inp = coeffs_s32[bi]
            workspace = np.empty((8, 8), dtype=np.int32)

            for c in range(8):
                z2 = inp[2, c]
                z3 = inp[6, c]
                z1 = (z2 + z3) * _FIX_0_541196100
                tmp2 = z1 + z3 * (-_FIX_1_847759065)
                tmp3 = z1 + z2 * _FIX_0_765366865

                z2e = inp[0, c]
                z3e = inp[4, c]
                tmp0 = (z2e + z3e) << _JPEG_DCT_CONST_BITS
                tmp1 = (z2e - z3e) << _JPEG_DCT_CONST_BITS

                tmp10 = tmp0 + tmp3
                tmp13 = tmp0 - tmp3
                tmp11 = tmp1 + tmp2
                tmp12 = tmp1 - tmp2

                tmp0o = inp[7, c]
                tmp1o = inp[5, c]
                tmp2o = inp[3, c]
                tmp3o = inp[1, c]

                z1o = tmp0o + tmp3o
                z2o = tmp1o + tmp2o
                z3o = tmp0o + tmp2o
                z4o = tmp1o + tmp3o
                z5 = (z3o + z4o) * _FIX_1_175875602

                tmp0o = tmp0o * _FIX_0_298631336
                tmp1o = tmp1o * _FIX_2_053119869
                tmp2o = tmp2o * _FIX_3_072711026
                tmp3o = tmp3o * _FIX_1_501321110

                z1o = z1o * (-_FIX_0_899976223)
                z2o = z2o * (-_FIX_2_562915447)
                z3o = z3o * (-_FIX_1_961570560)
                z4o = z4o * (-_FIX_0_390180644)
                z3o += z5
                z4o += z5

                tmp0o += z1o + z3o
                tmp1o += z2o + z4o
                tmp2o += z2o + z3o
                tmp3o += z1o + z4o

                workspace[0, c] = _dct_descale_i32(tmp10 + tmp3o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[7, c] = _dct_descale_i32(tmp10 - tmp3o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[1, c] = _dct_descale_i32(tmp11 + tmp2o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[6, c] = _dct_descale_i32(tmp11 - tmp2o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[2, c] = _dct_descale_i32(tmp12 + tmp1o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[5, c] = _dct_descale_i32(tmp12 - tmp1o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[3, c] = _dct_descale_i32(tmp13 + tmp0o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)
                workspace[4, c] = _dct_descale_i32(tmp13 - tmp0o, _JPEG_DCT_CONST_BITS - _JPEG_DCT_PASS1_BITS)

            row_out = np.empty((8, 8), dtype=np.int32)
            for r in range(8):
                z2 = workspace[r, 2]
                z3 = workspace[r, 6]
                z1 = (z2 + z3) * _FIX_0_541196100
                tmp2 = z1 + z3 * (-_FIX_1_847759065)
                tmp3 = z1 + z2 * _FIX_0_765366865

                tmp0 = (workspace[r, 0] + workspace[r, 4]) << _JPEG_DCT_CONST_BITS
                tmp1 = (workspace[r, 0] - workspace[r, 4]) << _JPEG_DCT_CONST_BITS

                tmp10 = tmp0 + tmp3
                tmp13 = tmp0 - tmp3
                tmp11 = tmp1 + tmp2
                tmp12 = tmp1 - tmp2

                tmp0o = workspace[r, 7]
                tmp1o = workspace[r, 5]
                tmp2o = workspace[r, 3]
                tmp3o = workspace[r, 1]

                z1o = tmp0o + tmp3o
                z2o = tmp1o + tmp2o
                z3o = tmp0o + tmp2o
                z4o = tmp1o + tmp3o
                z5 = (z3o + z4o) * _FIX_1_175875602

                tmp0o = tmp0o * _FIX_0_298631336
                tmp1o = tmp1o * _FIX_2_053119869
                tmp2o = tmp2o * _FIX_3_072711026
                tmp3o = tmp3o * _FIX_1_501321110

                z1o = z1o * (-_FIX_0_899976223)
                z2o = z2o * (-_FIX_2_562915447)
                z3o = z3o * (-_FIX_1_961570560)
                z4o = z4o * (-_FIX_0_390180644)
                z3o += z5
                z4o += z5

                tmp0o += z1o + z3o
                tmp1o += z2o + z4o
                tmp2o += z2o + z3o
                tmp3o += z1o + z4o

                row_out[r, 0] = _dct_descale_i32(tmp10 + tmp3o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 7] = _dct_descale_i32(tmp10 - tmp3o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 1] = _dct_descale_i32(tmp11 + tmp2o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 6] = _dct_descale_i32(tmp11 - tmp2o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 2] = _dct_descale_i32(tmp12 + tmp1o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 5] = _dct_descale_i32(tmp12 - tmp1o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 3] = _dct_descale_i32(tmp13 + tmp0o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)
                row_out[r, 4] = _dct_descale_i32(tmp13 - tmp0o, _JPEG_DCT_CONST_BITS + _JPEG_DCT_PASS1_BITS + 3)

            for rr in range(8):
                for cc in range(8):
                    v = row_out[rr, cc]
                    if v < -32768:
                        v = -32768
                    elif v > 32767:
                        v = 32767
                    out[bi, rr, cc] = np.int16(v)

        return out

    def idct_islow_blocks_fast(coeffs_s32: np.ndarray) -> np.ndarray:
        """Deterministic accelerated wrapper (bit-identical to idct_islow_blocks)."""
        if coeffs_s32.dtype != np.int32 or coeffs_s32.ndim != 3 or coeffs_s32.shape[1:] != (8, 8):
            raise ValueError(f"coeffs_s32 must be int32 (N, 8, 8), got {coeffs_s32.dtype} {coeffs_s32.shape}")
        c = np.ascontiguousarray(coeffs_s32)
        return _idct_islow_blocks_nb(c)


_STD_LUMA_Q = np.array([
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
], dtype=np.int32).reshape(8, 8)

_STD_CHROMA_Q = np.array([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
], dtype=np.int32).reshape(8, 8)


def _jpeg_quality_scale(quality: int) -> int:
    """libjpeg quality scaling (0 < quality <= 100)."""
    q = int(quality)
    if q <= 0:
        q = 1
    if q > 100:
        q = 100
    if q < 50:
        return (5000 + q // 2) // q
    return 200 - 2 * q


def make_quant_tables(quality: int) -> tuple[np.ndarray, np.ndarray]:
    """Create scaled (8x8) quant tables for luma/chroma."""
    scale = _jpeg_quality_scale(quality)

    def _scale_table(base: np.ndarray) -> np.ndarray:
        t = (base.astype(np.int32) * scale + 50) // 100
        t = np.clip(t, 1, 255).astype(np.uint16)
        return t

    return _scale_table(_STD_LUMA_Q), _scale_table(_STD_CHROMA_Q)


def quantize_islow_blocks(coeffs_s32: np.ndarray, qtbl_u16: np.ndarray) -> np.ndarray:
    """Quantize FDCT coefficients in a libjpeg JDCT_ISLOW-compatible way."""
    if coeffs_s32.dtype != np.int32 or coeffs_s32.ndim != 3 or coeffs_s32.shape[1:] != (8, 8):
        raise ValueError(f"coeffs_s32 must be int32 (N, 8, 8), got {coeffs_s32.dtype} {coeffs_s32.shape}")
    if qtbl_u16.dtype != np.uint16 or qtbl_u16.shape != (8, 8):
        raise ValueError(f"qtbl_u16 must be uint16 (8, 8), got {qtbl_u16.dtype} {qtbl_u16.shape}")

    div = (qtbl_u16.astype(np.int32) << 3)[None, :, :]

    v = coeffs_s32
    av = np.abs(v)
    q = (av + (div >> 1)) // div
    q = np.where(v < 0, -q, q)

    return q.astype(np.int16)


def dequantize_blocks(qcoeffs_s16: np.ndarray, qtbl_u16: np.ndarray) -> np.ndarray:
    """Dequantize quantized coefficients: deq = qcoeff * Q."""
    if qcoeffs_s16.dtype != np.int16 or qcoeffs_s16.ndim != 3 or qcoeffs_s16.shape[1:] != (8, 8):
        raise ValueError(f"qcoeffs_s16 must be int16 (N, 8, 8), got {qcoeffs_s16.dtype} {qcoeffs_s16.shape}")
    if qtbl_u16.dtype != np.uint16 or qtbl_u16.shape != (8, 8):
        raise ValueError(f"qtbl_u16 must be uint16 (8, 8), got {qtbl_u16.dtype} {qtbl_u16.shape}")

    Q = qtbl_u16.astype(np.int32)
    return (qcoeffs_s16.astype(np.int32) * Q[None, :, :]).astype(np.int32)


_ZIGZAG_64 = np.array([
     0,
     1,  8,
    16,  9,  2,
     3, 10, 17, 24,
    32, 25, 18, 11,  4,
     5, 12, 19, 26, 33, 40,
    48, 41, 34, 27, 20, 13,  6,
     7, 14, 21, 28, 35, 42, 49, 56,
    57, 50, 43, 36, 29, 22, 15,
    23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31,
    39, 46, 53, 60,
    61, 54, 47,
    55, 62,
    63,
], dtype=np.int32)

_INV_ZIGZAG_64 = np.empty(64, dtype=np.int32)
_INV_ZIGZAG_64[_ZIGZAG_64] = np.arange(64, dtype=np.int32)


def block_zigzag_s16(block_s16: np.ndarray) -> np.ndarray:
    """Return zigzag-scanned 1D array (64,) int16 from (8, 8) block."""
    if block_s16.shape != (8, 8):
        raise ValueError(f"block must be (8, 8), got {block_s16.shape}")
    flat = block_s16.reshape(-1)
    return flat[_ZIGZAG_64]


def block_invzigzag_s16(zz_s16: np.ndarray) -> np.ndarray:
    """Inverse zigzag: (64,) int16 -> (8, 8) int16 in natural order."""
    if zz_s16.shape != (64,):
        raise ValueError(f"zz_s16 must be (64,), got {zz_s16.shape}")
    out = np.empty(64, dtype=np.int16)
    out[_ZIGZAG_64] = zz_s16.astype(np.int16)
    return out.reshape(8, 8)


def _jpeg_category(v: int) -> int:
    """Number of bits required to represent magnitude of v (JPEG category)."""
    av = -v if v < 0 else v
    if av == 0:
        return 0
    return int(av.bit_length())


def _jpeg_value_bits(v: int) -> tuple[int, int]:
    """Return (size, bits) for JPEG amplitude coding."""
    size = _jpeg_category(v)
    if size == 0:
        return 0, 0
    if v >= 0:
        return size, v
    return size, v - 1 + (1 << size)


def _jpeg_bits_to_value(size: int, bits: int) -> int:
    """Inverse of '_jpeg_value_bits' mapping."""
    if size <= 0:
        return 0
    if bits < 0 or bits >= (1 << size):
        raise ValueError(f"bits out of range for size={size}: bits={bits}")
    msb = 1 << (size - 1)
    if bits & msb:
        return int(bits)
    return int(bits) - ((1 << size) - 1)


def rle_encode_block_baseline(qblk_s16: np.ndarray, prev_dc: int) -> tuple[int, tuple[int, int], list[tuple[int, int, int]]]:
    """Baseline JPEG RLE for one quantized 8x8 block."""
    if qblk_s16.dtype != np.int16 or qblk_s16.shape != (8, 8):
        raise ValueError(f"qblk_s16 must be int16 (8, 8), got {qblk_s16.dtype} {qblk_s16.shape}")

    zz = block_zigzag_s16(qblk_s16)
    dc = int(zz[0])
    diff = dc - int(prev_dc)
    dc_size, dc_bits = _jpeg_value_bits(diff)

    ac_syms: list[tuple[int, int, int]] = []
    run = 0
    for k in range(1, 64):
        v = int(zz[k])
        if v == 0:
            run += 1
            continue

        while run >= 16:
            ac_syms.append((15, 0, 0))
            run -= 16

        size, bits = _jpeg_value_bits(v)
        ac_syms.append((run, size, bits))
        run = 0

    if run > 0:
        ac_syms.append((0, 0, 0))

    return dc, (dc_size, dc_bits), ac_syms


def rle_decode_block_baseline(comp: str, dc_symbol: tuple[int, int], ac_stream: list[tuple[str, int, int, int]], ac_ptr: int, prev_dc: int) -> tuple[np.ndarray, int, int]:
    """Streaming variant: decode ONE block directly from the flat AC stream."""
    dc_size, dc_bits = dc_symbol
    dc_diff = _jpeg_bits_to_value(int(dc_size), int(dc_bits))
    dc = int(prev_dc) + int(dc_diff)

    zz = np.zeros(64, dtype=np.int16)
    zz[0] = np.int16(dc)

    k = 1
    n = len(ac_stream)

    while k < 64:
        if ac_ptr >= n:
            raise ValueError("AC stream ended unexpectedly mid-block")

        c, run, size, bits = ac_stream[ac_ptr]

        if c != comp:
            raise ValueError(f"AC stream component mismatch: expected {comp}, got {c}")

        ac_ptr += 1
        run = int(run)
        size = int(size)
        bits = int(bits)

        if run == 0 and size == 0:
            break

        if run == 15 and size == 0:
            k += 16
            if k > 64:
                raise ValueError("ZRL caused AC index overflow")
            continue

        k += run
        if k >= 64:
            raise ValueError("AC run caused index overflow")
        v = _jpeg_bits_to_value(size, bits)
        zz[k] = np.int16(v)
        k += 1
        if k > 64:
            raise ValueError("AC symbol write overflow")

    qblk = block_invzigzag_s16(zz)
    return qblk, dc, ac_ptr


def iter_mcu_block_indices(Hp: int, Wp: int, subsampling: str):
    """Yield (comp, dst_index) in baseline MCU order for one interleaved scan."""
    if subsampling == "444":
        mcu_h, mcu_w = 8, 8
        yh, yw = 1, 1
    elif subsampling == "422":
        mcu_h, mcu_w = 8, 16
        yh, yw = 1, 2
    elif subsampling == "420":
        mcu_h, mcu_w = 16, 16
        yh, yw = 2, 2
    else:
        raise ValueError(f"Unsupported subsampling: {subsampling}")

    mcu_rows = Hp // mcu_h
    mcu_cols = Wp // mcu_w

    bwY = Wp // 8
    bhY = Hp // 8

    if subsampling == "444":
        bwC = bwY
        bhC = bhY
    elif subsampling == "422":
        bwC = (Wp // 2) // 8
        bhC = bhY
    else:
        bwC = (Wp // 2) // 8
        bhC = (Hp // 2) // 8

    if bwY * 8 != Wp or bhY * 8 != Hp:
        raise ValueError("Hp/Wp must be multiples of 8")
    if subsampling in ("422", "420") and bwC * 8 != (Wp // 2):
        raise ValueError("Chroma width must align to 8 after subsampling")
    if subsampling == "420" and bhC * 8 != (Hp // 2):
        raise ValueError("Chroma height must align to 8 after subsampling")

    for my in range(mcu_rows):
        for mx in range(mcu_cols):
            for dy in range(yh):
                for dx in range(yw):
                    by = my * yh + dy
                    bx = mx * yw + dx
                    yi = by * bwY + bx
                    yield "Y", yi

            ci = my * bwC + mx
            yield "Cb", ci
            yield "Cr", ci


def _expected_block_counts(Hp: int, Wp: int, subsampling: str) -> tuple[int, int, int]:
    """Return expected block counts (Y, C, C) for padded size and subsampling."""
    bwY = Wp // 8
    bhY = Hp // 8
    y_cnt = bwY * bhY

    if subsampling == "444":
        c_cnt = y_cnt
    elif subsampling == "422":
        c_cnt = (Wp // 16) * (Hp // 8)
    elif subsampling == "420":
        c_cnt = (Wp // 16) * (Hp // 16)
    else:
        raise ValueError(f"Unsupported subsampling: {subsampling}")

    return y_cnt, c_cnt, c_cnt


import importlib, sys as _sys, os as _os
_MYJPEG_DIR = _os.path.dirname(_os.path.abspath(__file__))
try:
    _sys.path.insert(0, _MYJPEG_DIR)
    _cyhuff = importlib.import_module("myjpeg_huff")
    _HAS_CYHUFF = True
    _CYHUFF_IMPORT_ERR = None
except Exception as e:
    _cyhuff = None
    _HAS_CYHUFF = False
    _CYHUFF_IMPORT_ERR = repr(e)


def huffman_backend_info() -> str:
    """Module-level Huffman backend status."""
    if _HAS_CYHUFF:
        return "cython"
    if _CYHUFF_IMPORT_ERR:
        return f"python (cython import failed: {_CYHUFF_IMPORT_ERR})"
    return "python"


_STD_DC_LUMA_NR = np.array([
    0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
], dtype=np.int32)
_STD_DC_LUMA_VAL = np.array([
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0A, 0x0B
], dtype=np.int32)

_STD_AC_LUMA_NR = np.array([
    0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03,
    0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D
], dtype=np.int32)
_STD_AC_LUMA_VAL = np.array([
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA
], dtype=np.int32)

_STD_DC_CHROMA_NR = np.array([
    0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00
], dtype=np.int32)
_STD_DC_CHROMA_VAL = np.array([
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0A, 0x0B
], dtype=np.int32)

_STD_AC_CHROMA_NR = np.array([
    0x00, 0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04,
    0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77
], dtype=np.int32)
_STD_AC_CHROMA_VAL = np.array([
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
    0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
    0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
    0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA
], dtype=np.int32)


def _build_canonical_huffman(nrcodes_16: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical Huffman code+size tables for symbols."""
    if nrcodes_16.shape != (16,):
        raise ValueError("nrcodes_16 must be (16,)")
    n_total = int(np.sum(nrcodes_16))
    if values.shape[0] != n_total:
        raise ValueError(f"values length mismatch: {values.shape[0]} vs sum(nrcodes)={n_total}")

    codes = np.zeros(256, dtype=np.int32)
    sizes = np.zeros(256, dtype=np.int32)

    k = 0
    code = 0
    for l in range(1, 17):
        n = int(nrcodes_16[l - 1])
        for _ in range(n):
            sym = int(values[k])
            codes[sym] = np.int32(code)
            sizes[sym] = np.int32(l)
            code += 1
            k += 1
        code <<= 1

    return codes, sizes


class _BitWriter:
    """MSB-first bit writer with JPEG byte stuffing."""

    def __init__(self):
        self._out = bytearray()
        self._acc = 0
        self._nbits = 0
        self._total_bits = 0

    def put_bits(self, bits: int, n: int):
        """Append `n` bits from `bits` (MSB-first) to the stream."""
        if n < 0 or n > 32:
            raise ValueError(f"invalid nbits: {n}")
        if n == 0:
            return

        bits &= (1 << n) - 1

        self._acc = (self._acc << n) | bits
        self._nbits += n
        self._total_bits += n

        while self._nbits >= 8:
            shift = self._nbits - 8
            byte = (self._acc >> shift) & 0xFF
            self._out.append(byte)
            if byte == 0xFF:
                self._out.append(0x00)
            self._nbits -= 8
            if self._nbits:
                self._acc &= (1 << self._nbits) - 1
            else:
                self._acc = 0

    def flush_with_ones(self):
        """Flush remaining bits by padding with 1s (JPEG encoder convention)."""
        if self._nbits != 0:
            pad = (1 << (8 - self._nbits)) - 1
            self.put_bits(pad, 8 - self._nbits)

    def get_bytes_and_bitlen(self) -> tuple[bytes, int]:
        return bytes(self._out), int(self._total_bits)

class _BitReader:
    """MSB-first bit reader with JPEG byte unstuffing."""

    def __init__(self, data: bytes, valid_bits: int):
        self._data = data
        self._valid_bits = int(valid_bits)
        self._byte_i = 0
        self._acc = 0
        self._nbits = 0
        self._bits_read = 0

    def _read_next_byte(self) -> int:
        if self._byte_i >= len(self._data):
            raise EOFError("bitstream ended")
        b = self._data[self._byte_i]
        self._byte_i += 1

        if b == 0xFF:
            if self._byte_i < len(self._data) and self._data[self._byte_i] == 0x00:
                self._byte_i += 1
            else:
                raise ValueError("unexpected marker-like 0xFF byte without 0x00 stuffing")
        return b

    def _ensure_bits(self, n: int):
        """Ensure at least `n` bits are available in the accumulator."""
        while self._nbits < n:
            b = self._read_next_byte()
            self._acc = (self._acc << 8) | b
            self._nbits += 8

    def get_bit(self) -> int:
        """Fast path for reading a single bit (hot in Huffman decoding)."""
        if self._bits_read + 1 > self._valid_bits:
            raise EOFError("no more valid bits")
        if self._nbits < 1:
            b = self._read_next_byte()
            self._acc = (self._acc << 8) | b
            self._nbits += 8
        self._nbits -= 1
        self._bits_read += 1
        bit = (self._acc >> self._nbits) & 1
        if self._nbits:
            self._acc &= (1 << self._nbits) - 1
        else:
            self._acc = 0
        return int(bit)

    def get_bits(self, n: int) -> int:
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return 0
        if n == 1:
            return self.get_bit()
        if self._bits_read + n > self._valid_bits:
            raise EOFError("no more valid bits")

        self._ensure_bits(n)
        shift = self._nbits - n
        v = (self._acc >> shift) & ((1 << n) - 1)

        self._nbits -= n
        self._bits_read += n
        if self._nbits:
            self._acc &= (1 << self._nbits) - 1
        else:
            self._acc = 0
        return int(v)

    def peek_bits(self, n: int) -> int:
        """Peek next `n` bits without consuming (MSB-first)."""
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return 0
        if self._bits_read + n > self._valid_bits:
            raise EOFError("no more valid bits")
        self._ensure_bits(n)
        shift = self._nbits - n
        v = (self._acc >> shift) & ((1 << n) - 1)
        return int(v)

    def drop_bits(self, n: int) -> None:
        """Consume (drop) `n` bits without returning a value."""
        if n < 0:
            raise ValueError("n must be >= 0")
        if n == 0:
            return
        if self._bits_read + n > self._valid_bits:
            raise EOFError("no more valid bits")
        self._ensure_bits(n)
        self._nbits -= n
        self._bits_read += n
        if self._nbits:
            self._acc &= (1 << self._nbits) - 1
        else:
            self._acc = 0


    def align_to_byte(self) -> None:
        """Moves the logical position to the next byte boundary (discards the flush_with_ones() padding of the
        encoder)."""
        pad = (-self._bits_read) % 8
        if pad:
            self.drop_bits(pad)

    def try_consume_marker(self, marker_second_byte: int = 0xD0) -> bool:
        """Assumes a call right after align_to_byte()."""
        if self._byte_i + 1 >= len(self._data):
            return False
        if self._data[self._byte_i] == 0xFF and self._data[self._byte_i + 1] == marker_second_byte:
            self._byte_i += 2
            return True
        return False

    def scan_forward_to_marker(self, marker_second_byte: int = 0xD0) -> bool:
        """Assumes a call right after align_to_byte()."""
        i = self._byte_i
        n = len(self._data)
        while i + 1 < n:
            if self._data[i] == 0xFF and self._data[i + 1] == marker_second_byte:
                self._byte_i = i + 2
                return True
            i += 1
        self._byte_i = n
        return False

    def set_valid_bits(self, valid_bits: int) -> None:
        """V4: when the exact byte position of the next marker is known, declares the data valid only up to that
        point."""
        self._valid_bits = int(valid_bits)

    @property
    def bits_read(self) -> int:
        return self._bits_read


class _HuffmanDecoder:
    """Simple canonical Huffman decoder using a binary tree."""

    def __init__(self, nrcodes_16: np.array, values: np.ndarray):
        self._root = {}
        codes, sizes = _build_canonical_huffman(nrcodes_16, values)
        self._codes = codes
        self._sizes = sizes

        for sym in range(256):
            l = int(sizes[sym])
            if l == 0:
                continue
            code = int(codes[sym])
            node = self._root
            for i in range(l - 1, -1, -1):
                b = (code >> i) & 1
                if b not in node:
                    node[b] = {}
                node = node[b]
            node["sym"] = sym

        self._look_bits = 10
        self._look_sym = np.full((1 << self._look_bits,), -1, dtype=np.int16)
        self._look_len = np.zeros((1 << self._look_bits,), dtype=np.uint8)

        for sym in range(256):
            l = int(sizes[sym])
            if l == 0 or l > self._look_bits:
                continue
            code = int(codes[sym])
            start = code << (self._look_bits - l)
            end = start + (1 << (self._look_bits - l))
            self._look_sym[start:end] = np.int16(sym)
            self._look_len[start:end] = np.uint8(l)

    def decode_symbol(self, br: _BitReader) -> int:
        remaining = br._valid_bits - br._bits_read
        if remaining >= self._look_bits:
            v = br.peek_bits(self._look_bits)
            l = int(self._look_len[v])
            if l != 0:
                br.drop_bits(l)
                return int(self._look_sym[v])

        node = self._root
        while True:
            bit = br.get_bit()
            if bit not in node:
                raise ValueError("invalid Huffman code")
            node = node[bit]
            if "sym" in node:
                return int(node["sym"])


def _huff_put_symbol(bw: _BitWriter, codes: np.ndarray, sizes: np.ndarray, sym: int):
    c = int(codes[sym])
    s = int(sizes[sym])
    if s <= 0:
        raise ValueError(f"undefined Huffman symbol: {sym}")
    bw.put_bits(c, s)


def _huffman_encode_block_streaming(
        bw: _BitWriter,
        blk_q: np.ndarray,
        prev_dc: int,
        dc_codes: np.ndarray,
        dc_sizes: np.ndarray,
        ac_codes: np.ndarray,
        ac_sizes: np.ndarray,
) -> int:
    """Encode one quantized 8x8 block directly into the bitstream (no Python list allocation)."""
    if blk_q.dtype != np.int16 or blk_q.shape != (8, 8):
        raise ValueError(f"blk_q must be int16 (8, 8), got {blk_q.dtype} {blk_q.shape}")

    put_bits = bw.put_bits
    dc_codes_l = dc_codes
    dc_sizes_l = dc_sizes
    ac_codes_l = ac_codes
    ac_sizes_l = ac_sizes

    flat = blk_q.reshape(64)
    zz = flat[_ZIGZAG_64]

    dc = int(zz[0])
    diff = dc - int(prev_dc)
    dc_size, dc_bits = _jpeg_value_bits(diff)

    sym = int(dc_size)
    s = int(dc_sizes_l[sym])
    if s <= 0:
        raise ValueError(f"undefined Huffman symbol: {sym}")
    put_bits(int(dc_codes_l[sym]), s)
    if dc_size:
        put_bits(int(dc_bits), int(dc_size))

    run = 0
    for k in range(1, 64):
        v = int(zz[k])
        if v == 0:
            run += 1
            continue

        while run >= 16:
            sym = 0xF0
            s = int(ac_sizes_l[sym])
            if s <= 0:
                raise ValueError(f"undefined Huffman symbol: {sym}")
            put_bits(int(ac_codes_l[sym]), s)
            run -= 16

        size, bits = _jpeg_value_bits(v)
        rs = (run << 4) | int(size)
        sym = int(rs)
        s = int(ac_sizes_l[sym])
        if s <= 0:
            raise ValueError(f"undefined Huffman symbol: {sym}")
        put_bits(int(ac_codes_l[sym]), s)
        if size:
            put_bits(int(bits), int(size))
        run = 0

    if run > 0:
        sym = 0x00
        s = int(ac_sizes_l[sym])
        if s <= 0:
            raise ValueError(f"undefined Huffman symbol: {sym}")
        put_bits(int(ac_codes_l[sym]), s)

    return dc


def _huff_build_std_tables() -> dict:
    """Return dict of canonical (codes, sizes) and decoders for Y/C tables."""
    ydc_codes, ydc_sizes = _build_canonical_huffman(_STD_DC_LUMA_NR, _STD_DC_LUMA_VAL)
    yac_codes, yac_sizes = _build_canonical_huffman(_STD_AC_LUMA_NR, _STD_AC_LUMA_VAL)
    cdc_codes, cdc_sizes = _build_canonical_huffman(_STD_DC_CHROMA_NR, _STD_DC_CHROMA_VAL)
    cac_codes, cac_sizes = _build_canonical_huffman(_STD_AC_CHROMA_NR, _STD_AC_CHROMA_VAL)

    return {
        "Y": {
            "DC": {"codes": ydc_codes, "sizes": ydc_sizes, "dec": _HuffmanDecoder(_STD_DC_LUMA_NR, _STD_DC_LUMA_VAL)},
            "AC": {"codes": yac_codes, "sizes": yac_sizes, "dec": _HuffmanDecoder(_STD_AC_LUMA_NR, _STD_AC_LUMA_VAL)},
        },
        "C": {
            "DC": {"codes": cdc_codes, "sizes": cdc_sizes, "dec": _HuffmanDecoder(_STD_DC_CHROMA_NR, _STD_DC_CHROMA_VAL)},
            "AC": {"codes": cac_codes, "sizes": cac_sizes, "dec": _HuffmanDecoder(_STD_AC_CHROMA_NR, _STD_AC_CHROMA_VAL)},
        },
    }


def huffman_encode_component_stream(
        comp: str,
        Y_q: np.ndarray,
        Cb_q: np.ndarray,
        Cr_q: np.ndarray,
        Hp: int,
        Wp: int,
        subsampling: str,
        huff_tables: dict,
) -> tuple[bytes, int]:
    """Encode ONE component's entropy-coded bitstream using standard Huffman tables."""
    if comp not in ("Y", "Cb", "Cr"):
        raise ValueError("comp must be Y/Cb/Cr")

    if _HAS_CYHUFF:
        return _cyhuff.huff_encode_component_stream(comp, Y_q, Cb_q, Cr_q, int(Hp), int(Wp), str(subsampling))

    ht = huff_tables["Y" if comp == "Y" else "C"]
    dc_codes, dc_sizes = ht["DC"]["codes"], ht["DC"]["sizes"]
    ac_codes, ac_sizes = ht["AC"]["codes"], ht["AC"]["sizes"]

    bw = _BitWriter()
    prev_dc = 0

    for ctag, idx in iter_mcu_block_indices(Hp, Wp, subsampling):
        if ctag != comp:
            continue
        if comp == "Y":
            blk = Y_q[idx]
        elif comp == "Cb":
            blk = Cb_q[idx]
        else:
            blk = Cr_q[idx]

        prev_dc = _huffman_encode_block_streaming(
            bw=bw,
            blk_q=blk,
            prev_dc=prev_dc,
            dc_codes=dc_codes,
            dc_sizes=dc_sizes,
            ac_codes=ac_codes,
            ac_sizes=ac_sizes,
        )

    bw.flush_with_ones()
    return bw.get_bytes_and_bitlen()


def _decode_one_block_from_stream_inplace(
        br: _BitReader,
        dc_dec: _HuffmanDecoder,
        ac_dec: _HuffmanDecoder,
        prev_dc: int,
        out_blk: np.ndarray,
) -> int:
    """Decode one 8x8 quantized block from a Huffman-coded stream into `out_blk` (in-place)."""
    decode_dc = dc_dec.decode_symbol
    decode_ac = ac_dec.decode_symbol
    get_bits = br.get_bits

    out_blk.fill(np.int16(0))
    flat = out_blk.reshape(64)

    dc_size = decode_dc(br)
    if dc_size < 0 or dc_size > 11:
        raise ValueError(f"invalid DC size: {dc_size}")
    dc_bits = get_bits(dc_size) if dc_size else 0
    dc_diff = _jpeg_bits_to_value(int(dc_size), int(dc_bits))
    dc = int(prev_dc) + int(dc_diff)
    flat[0] = np.int16(dc)

    k = 1
    while k < 64:
        rs = decode_ac(br)
        if rs == 0x00:
            break
        if rs == 0xF0:
            k += 16
            if k > 64:
                raise ValueError("ZRL overflow")
            continue

        run = (rs >> 4) & 0xF
        size = rs & 0xF

        k += run
        if k >= 64:
            raise ValueError("AC run overflow")

        bits = get_bits(size) if size else 0
        v = _jpeg_bits_to_value(int(size), int(bits))
        flat[int(_ZIGZAG_64[k])] = np.int16(v)
        k += 1

    return dc


def _decode_one_block_from_stream(
        br: _BitReader,
        dc_dec: _HuffmanDecoder,
        ac_dec: _HuffmanDecoder,
        prev_dc: int,
) -> tuple[np.ndarray, int]:
    """Backward-compatible wrapper that allocates and returns a new block."""
    qblk = np.empty((8, 8), dtype=np.int16)
    dc = _decode_one_block_from_stream_inplace(br, dc_dec, ac_dec, prev_dc, qblk)
    return qblk, dc


def huffman_decode_component_stream_into_blocks(
        comp: str,
        data: bytes,
        valid_bits: int,
        Hp: int,
        Wp: int,
        subsampling: str,
        huff_tables: dict,
        Y_q: np.ndarray,
        Cb_q: np.ndarray,
        Cr_q: np.ndarray,
) -> bool:
    """Decode ONE component stream and scatter decoded blocks into given arrays."""
    if comp not in ("Y", "Cb", "Cr"):
        raise ValueError("comp must be Y/Cb/Cr")

    if _HAS_CYHUFF:
        try:
            failed = _cyhuff.huff_decode_component_stream_into_blocks(
                comp,
                data,
                int(valid_bits),
                int(Hp),
                int(Wp),
                str(subsampling),
                Y_q,
                Cb_q,
                Cr_q,
            )
        except (EOFError, ValueError):
            return True
        return bool(failed)

    ht = huff_tables["Y" if comp == "Y" else "C"]
    dc_dec = ht["DC"]["dec"]
    ac_dec = ht["AC"]["dec"]

    br = _BitReader(data, valid_bits)
    prev_dc = 0
    error_concealment = False

    for ctag, dst_i in iter_mcu_block_indices(Hp, Wp, subsampling):
        if ctag != comp:
            continue

        if comp == "Y":
            out_blk = Y_q[dst_i]
        elif comp == "Cb":
            out_blk = Cb_q[dst_i]
        else:
            out_blk = Cr_q[dst_i]

        if error_concealment:
            out_blk[:] = 0
            continue

        try:
            prev_dc = _decode_one_block_from_stream_inplace(br, dc_dec, ac_dec, prev_dc, out_blk)
        except (EOFError, ValueError):
            out_blk[:] = 0
            error_concealment = True

    return error_concealment


def jpeg_encode(
        rgb_u8: np.ndarray,
        *,
        quality: int = 100,
        subsampling: str = "444",
        up420_mode: str = "2d",
        include_tables_in_payload: bool = False,
) -> dict:
    """Encode RGB uint8 image into a MyJPEG payload."""
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"rgb_u8 must be uint8 (H, W, 3), got {rgb_u8.dtype} {rgb_u8.shape}")

    H, W = rgb_u8.shape[:2]

    qtbl_y, qtbl_c = make_quant_tables(int(quality))

    ycbcr_u8 = rgb_to_ycbcr_jpeg(rgb_u8)

    ycbcr_pad, (pad_h, pad_w) = pad_to_mcu(ycbcr_u8, subsampling=str(subsampling))
    Hp, Wp = ycbcr_pad.shape[:2]

    Y = ycbcr_pad[..., 0]
    Cb = ycbcr_pad[..., 1]
    Cr = ycbcr_pad[..., 2]

    Cb_sub, Cr_sub = subsample_chroma(Cb, Cr, subsampling=str(subsampling))

    Y_ls = level_shift_u8_to_s16(Y)
    Cb_ls = level_shift_u8_to_s16(Cb_sub)
    Cr_ls = level_shift_u8_to_s16(Cr_sub)

    Y_blocks = split_into_blocks_8x8(Y_ls)
    Cb_blocks = split_into_blocks_8x8(Cb_ls)
    Cr_blocks = split_into_blocks_8x8(Cr_ls)

    if _HAS_NUMBA:
        Y_dct = fdct_islow_blocks_fast(Y_blocks)
        Cb_dct = fdct_islow_blocks_fast(Cb_blocks)
        Cr_dct = fdct_islow_blocks_fast(Cr_blocks)
    else:
        Y_dct = fdct_islow_blocks(Y_blocks)
        Cb_dct = fdct_islow_blocks(Cb_blocks)
        Cr_dct = fdct_islow_blocks(Cr_blocks)

    Y_q = quantize_islow_blocks(Y_dct, qtbl_y)
    Cb_q = quantize_islow_blocks(Cb_dct, qtbl_c)
    Cr_q = quantize_islow_blocks(Cr_dct, qtbl_c)

    huff_tables = _huff_build_std_tables()

    y_bytes, y_bits = huffman_encode_component_stream(
        "Y", Y_q, Cb_q, Cr_q, Hp, Wp, str(subsampling), huff_tables
    )
    cb_bytes, cb_bits = huffman_encode_component_stream(
        "Cb", Y_q, Cb_q, Cr_q, Hp, Wp, str(subsampling), huff_tables
    )
    cr_bytes, cr_bits = huffman_encode_component_stream(
        "Cr", Y_q, Cb_q, Cr_q, Hp, Wp, str(subsampling), huff_tables
    )

    payload = {
        "streams": {
            "Y": {"bytes": y_bytes, "bits": int(y_bits)},
            "Cb": {"bytes": cb_bytes, "bits": int(cb_bits)},
            "Cr": {"bytes": cr_bytes, "bits": int(cr_bits)},
        },
        "subsampling": str(subsampling),
        "quality": int(quality),
        "up420_mode": str(up420_mode),
        "orig_hw": (int(H), int(W)),
        "pad_hw": (int(Hp), int(Wp)),
        "pad": (int(pad_h), int(pad_w)),
        "huff_backend": huffman_backend_info(),
    }

    if include_tables_in_payload:
        payload["qtbl_y"] = np.array(qtbl_y, copy=True)
        payload["qtbl_c"] = np.array(qtbl_c, copy=True)

    return payload


def jpeg_decode(payload: dict) -> np.ndarray:
    """Decode MyJPEG payload into an RGB uint8 image."""
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dict")

    streams = payload["streams"]
    subsampling = str(payload["subsampling"])
    up420_mode = str(payload.get("up420_mode", "2d"))
    H, W = payload["orig_hw"]
    Hp, Wp = payload["pad_hw"]
    pad_h, pad_w = payload["pad"]

    if "qtbl_y" in payload and "qtbl_c" in payload:
        qtbl_y = payload["qtbl_y"].astype(np.uint16, copy=False)
        qtbl_c = payload["qtbl_c"].astype(np.uint16, copy=False)
    else:
        qtbl_y, qtbl_c = make_quant_tables(int(payload["quality"]))

    huff_tables = _huff_build_std_tables()

    y_cnt, cb_cnt, cr_cnt = _expected_block_counts(int(Hp), int(Wp), subsampling)
    Y_q2 = np.zeros((y_cnt, 8, 8), dtype=np.int16)
    Cb_q2 = np.zeros((cb_cnt, 8, 8), dtype=np.int16)
    Cr_q2 = np.zeros((cr_cnt, 8, 8), dtype=np.int16)

    huffman_decode_component_stream_into_blocks(
        "Y", streams["Y"]["bytes"], int(streams["Y"]["bits"]), int(Hp), int(Wp), subsampling, huff_tables, Y_q2, Cb_q2, Cr_q2
    )
    huffman_decode_component_stream_into_blocks(
        "Cb", streams["Cb"]["bytes"], int(streams["Cb"]["bits"]), int(Hp), int(Wp), subsampling, huff_tables, Y_q2, Cb_q2, Cr_q2
    )
    huffman_decode_component_stream_into_blocks(
        "Cr", streams["Cr"]["bytes"], int(streams["Cr"]["bits"]), int(Hp), int(Wp), subsampling, huff_tables, Y_q2, Cb_q2, Cr_q2
    )

    Y_deq = dequantize_blocks(Y_q2, qtbl_y)
    Cb_deq = dequantize_blocks(Cb_q2, qtbl_c)
    Cr_deq = dequantize_blocks(Cr_q2, qtbl_c)

    if _HAS_NUMBA:
        Y_idct = idct_islow_blocks_fast(Y_deq)
        Cb_idct = idct_islow_blocks_fast(Cb_deq)
        Cr_idct = idct_islow_blocks_fast(Cr_deq)
    else:
        Y_idct = idct_islow_blocks(Y_deq)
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

    Y_post = inv_level_shift_s16_to_u8(Y_merge)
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
