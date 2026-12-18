"""Lossless coding of the quality map sent as side information.

Input: quality map.
Output: quality-map bitstream, and back.
"""

import numpy as np
from implementation.source_coding.AttentionJPEGV2 import attn_patch_block_rects_14x14


class BitWriter:
    def __init__(self):
        self._bits: list[int] = []

    def write(self, val: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            self._bits.append((val >> i) & 1)

    def to_bytes(self) -> bytes:
        bits = self._bits
        pad = (-len(bits)) % 8
        bits = bits + [0] * pad
        return bytes(
            sum(bits[i + j] << (7 - j) for j in range(8))
            for i in range(0, len(bits), 8)
        )


class BitReader:
    def __init__(self, data: bytes):
        self._bits = [((b >> (7 - i)) & 1) for b in data for i in range(8)]
        self._pos = 0

    def read(self, n: int) -> int:
        val = sum(self._bits[self._pos + i] << (n - 1 - i) for i in range(n))
        self._pos += n
        return val


def _write_dpcm(bw: BitWriter, q: int, prev_q: int) -> int:
    """Write 5-bit DPCM delta; return q (new reference)."""
    delta = q - prev_q
    if -16 <= delta <= 14:
        bw.write(delta + 16, 5)
    else:
        bw.write(31, 5)
        bw.write(q, 7)
    return q


def _read_dpcm(br: BitReader, prev_q: int) -> int:
    """Read 5-bit DPCM field; return decoded q."""
    code = br.read(5)
    if code == 31:
        return br.read(7)
    return prev_q + (code - 16)


def encode_quality_map(payload: dict) -> bytes:
    """Encode quality map from a V3 patchwise payload → raw bit-packed bytes."""
    Hp, Wp       = payload["pad_hw"]
    _, _, rects  = attn_patch_block_rects_14x14(Hp, Wp)
    keep_mask    = np.asarray(payload["attn_v2"]["keep_mask_196"],  dtype=bool)
    patch_q      = np.asarray(payload["attn_v2"]["patch_q_196_u8"], dtype=np.uint8)
    keep_block_q = payload.get("keep_block_q", {})

    bw = BitWriter()

    for p in range(196):
        bw.write(1 if keep_mask[p] else 0, 1)

    prev_q = None
    for p in range(196):
        if not keep_mask[p]:
            continue
        if p in keep_block_q:
            q_arr = np.asarray(keep_block_q[p], dtype=np.uint8).reshape(-1)
        else:
            q_arr = np.full(len(rects[p]), max(1, int(patch_q[p])), dtype=np.uint8)
        for q in q_arr.tolist():
            if prev_q is None:
                bw.write(q, 7)
                prev_q = q
            else:
                prev_q = _write_dpcm(bw, q, prev_q)

    prev_q = None
    for p in range(196):
        if keep_mask[p]:
            continue
        q = int(patch_q[p])
        if prev_q is None:
            bw.write(q, 7)
            prev_q = q
        else:
            prev_q = _write_dpcm(bw, q, prev_q)

    return bw.to_bytes()


def decode_quality_map(data: bytes, H: int, W: int) -> dict:
    """Decode quality map bytes (raw, no zlib)."""
    br          = BitReader(data)
    Hp          = ((H + 7) // 8) * 8
    Wp          = ((W + 7) // 8) * 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)

    keep_mask = np.zeros(196, dtype=bool)
    try:
        for p in range(196):
            keep_mask[p] = bool(br.read(1))
    except Exception:
        pass

    keep_block_q: dict = {}
    prev_q       = None
    last_q       = 50
    decode_failed = False
    for p in range(196):
        if not keep_mask[p]:
            continue
        by0, by1, bx0, bx1 = [int(x) for x in rects[p].tolist()]
        n     = (by1 - by0) * (bx1 - bx0)
        q_arr = np.full(n, last_q, dtype=np.uint8)
        if not decode_failed:
            for j in range(n):
                try:
                    if prev_q is None:
                        q = br.read(7)
                        prev_q = q
                    else:
                        q      = _read_dpcm(br, prev_q)
                        prev_q = q
                    q = max(1, int(q))
                    q_arr[j] = q
                    last_q   = q
                except Exception:
                    decode_failed = True
                    q_arr[j:] = last_q
                    break
        keep_block_q[p] = q_arr

    degrade_q = np.full(196, last_q, dtype=np.uint8)
    prev_q    = None
    for p in range(196):
        if keep_mask[p]:
            continue
        if decode_failed:
            degrade_q[p] = last_q
            continue
        try:
            if prev_q is None:
                q = br.read(7)
            else:
                q = _read_dpcm(br, prev_q)
            q = max(1, int(q))
            degrade_q[p] = q
            prev_q       = q
            last_q       = q
        except Exception:
            decode_failed = True
            degrade_q[p] = last_q

    return {"keep_mask": keep_mask, "keep_block_q": keep_block_q, "degrade_q": degrade_q}
