"""Finds the failed patches from the CRC results available at the receiver.

Input: CRC result of each codeword and the codeword-to-patch mapping.
Output: failed-patch mask on the 14 x 14 grid.
"""
import numpy as np

from implementation.source_coding import MyJPEG
from implementation.source_coding.AttentionJPEGV2 import attn_patch_block_rects_14x14


def bad_byte_mask(n_bytes: int, crc_pass: np.ndarray, K: int, n_sent: int | None = None) -> np.ndarray:
    """(n_bytes,) bool."""
    bad = np.zeros(n_bytes, dtype=bool)
    for k in np.flatnonzero(~np.asarray(crc_pass, dtype=bool)):
        b0 = (k * K) // 8
        b1 = -(-((k + 1) * K) // 8)
        bad[b0:min(b1, n_bytes)] = True
    if n_sent is not None and n_sent < n_bytes:
        bad[n_sent:] = True
    return bad


COMPS = ('Y', 'Cb', 'Cr')


def v3_patch_fail(payload_tx: dict, group_idx_lists: list, sent_lens: list,
                  crcs: list, Ks: list) -> np.ndarray:
    """V3 codec payload (UEP tiers of TG-SSCC, or the single group of Attention JPEG + Polar)."""
    fail = np.zeros((3, 196), dtype=bool)
    patches = payload_tx['patches']
    for idx_list, n_sent, crc, K in zip(group_idx_lists, sent_lens, crcs, Ks):
        segs = []
        for p in idx_list:
            st = patches[p].get('streams', {})
            segs += [(p, ci, len(st[c]['bytes'])) for ci, c in enumerate(COMPS) if c in st]
        bad = bad_byte_mask(int(sum(n for _, _, n in segs)), crc, K, n_sent)
        off = 0
        for p, ci, n in segs:
            if n and bad[off:off + n].any():
                fail[ci, p] = True
            off += n
    return fail


def _trusted_block_count(comp: str, data: bytes, Hp: int, Wp: int, subsampling: str) -> tuple[int, list]:
    """Number of blocks fully decoded from the trusted leading bytes (data) only, and the block index order."""
    ht = MyJPEG._huff_build_std_tables()['Y' if comp == 'Y' else 'C']
    order = [i for c, i in MyJPEG.iter_mcu_block_indices(Hp, Wp, subsampling) if c == comp]
    br = MyJPEG._BitReader(data, len(data) * 8)
    blk = np.empty((8, 8), dtype=np.int16)
    prev_dc, n_ok = 0, 0
    for _ in order:
        try:
            prev_dc = MyJPEG._decode_one_block_from_stream_inplace(
                br, ht['DC']['dec'], ht['AC']['dec'], prev_dc, blk)
        except (EOFError, ValueError):
            break
        n_ok += 1
    return n_ok, order


def uniform_patch_fail(payload_tx: dict, crc: np.ndarray, K: int, n_sent: int,
                       rx_bytes: bytes) -> np.ndarray:
    """JPEG + Polar (the whole image is one Y|Cb|Cr stream)."""
    sub = str(payload_tx['subsampling'])
    if sub != '444':
        raise NotImplementedError('uniform_patch_fail: only 4:4:4 is supported')
    Hp, Wp = (int(x) for x in payload_tx['pad_hw'])
    lens = [len(payload_tx['streams'][c]['bytes']) for c in ('Y', 'Cb', 'Cr')]
    total = sum(lens)
    bad = bad_byte_mask(total, crc, K, n_sent)
    first_bad = int(np.argmax(bad)) if bad.any() else total

    Bw = Wp // 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)
    fail = np.zeros((3, 196), dtype=bool)
    start = 0
    for ci, (comp, n) in enumerate(zip(COMPS, lens)):
        if first_bad < start + n:
            blk_bad = np.zeros((Hp // 8, Bw), dtype=bool)
            trusted = rx_bytes[start:max(start, first_bad)]
            n_ok, order = _trusted_block_count(comp, trusted, Hp, Wp, sub)
            for i in order[n_ok:]:
                blk_bad[i // Bw, i % Bw] = True
            fail[ci] = [blk_bad[by0:by1, bx0:bx1].any() for by0, by1, bx0, bx1 in rects]
        start += n
    return fail


def _bilinear(img: np.ndarray, fail_196: np.ndarray) -> np.ndarray:
    """bilinear_patch_repair with a fallback for QhullError."""
    from scipy.spatial import QhullError
    import scipy.interpolate as si
    from implementation.retransmission import patch_repair as pr
    try:
        return pr.bilinear_patch_repair(img, fail_196)
    except QhullError:
        orig = si.griddata
        si.griddata = lambda pts, vals, xi, method='linear', **kw: orig(pts, vals, xi, method='nearest')
        try:
            return pr.bilinear_patch_repair(img, fail_196)
        finally:
            si.griddata = orig


def repair(recon: np.ndarray, fail3: np.ndarray, unit: str = 'patch') -> np.ndarray:
    """unit='patch': interpolates a patch with any lost component as a whole (RGB)."""
    if unit == 'patch':
        return _bilinear(recon, fail3.any(axis=0))
    if not fail3.any():
        return recon.copy()
    ycc = MyJPEG.rgb_to_ycbcr_jpeg(recon).astype(np.uint8)
    for ci in range(3):
        if fail3[ci].any():
            plane3 = np.repeat(ycc[:, :, ci:ci + 1], 3, axis=2)
            ycc[:, :, ci] = _bilinear(plane3, fail3[ci])[:, :, 0]
    return MyJPEG.ycbcr_to_rgb_jpeg(ycc)
