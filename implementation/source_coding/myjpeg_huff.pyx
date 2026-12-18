# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False

"""Cython Huffman coding of the JPEG coefficients (used by MyJPEG.py).

Input: quantized DCT blocks, or a received bitstream.
Output: Huffman bitstream, or decoded DCT blocks.
"""

from libc.stdint cimport uint8_t, uint16_t, uint32_t, int16_t, int32_t
from libc.stdlib cimport malloc, free

import numpy as np
cimport numpy as cnp

cnp.import_array()


cdef int ZIGZAG_64[64]
ZIGZAG_64[:] = [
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
]


cdef uint8_t STD_DC_LUMA_NR[16]
STD_DC_LUMA_NR[:] = [
    0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
]

cdef uint8_t STD_DC_LUMA_VAL[12]
STD_DC_LUMA_VAL[:] = [
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0A, 0x0B
]

cdef uint8_t STD_AC_LUMA_NR[16]
STD_AC_LUMA_NR[:] = [
    0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03,
    0x05, 0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7D
]

cdef uint8_t STD_AC_LUMA_VAL[162]
STD_AC_LUMA_VAL[:] = [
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
]

cdef uint8_t STD_DC_CHROMA_NR[16]
STD_DC_CHROMA_NR[:] = [
    0x00, 0x03, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00
]

cdef uint8_t STD_DC_CHROMA_VAL[12]
STD_DC_CHROMA_VAL[:] = [
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0x08, 0x09, 0x0A, 0x0B
]

cdef uint8_t STD_AC_CHROMA_NR[16]
STD_AC_CHROMA_NR[:] = [
    0x00, 0x02, 0x01, 0x02, 0x04, 0x04, 0x03, 0x04,
    0x07, 0x05, 0x04, 0x04, 0x00, 0x01, 0x02, 0x77
]

cdef uint8_t STD_AC_CHROMA_VAL[162]
STD_AC_CHROMA_VAL[:] = [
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
]


cdef struct HuffDec:
    int mincode[17]
    int maxcode[17]
    int valptr[17]
    uint8_t huffval[256]
    int huffval_len
    uint16_t look_sym[1<<10]
    uint8_t  look_len[1<<10]

cdef void _build_huffdec(HuffDec* hd, const uint8_t* nrcodes16, int nrc_len,
                        const uint8_t* values, int vlen) nogil:
    cdef int i, l, k, code, si
    cdef int p = 0
    hd.huffval_len = vlen
    for i in range(vlen):
        hd.huffval[i] = values[i]

    code = 0
    k = 0
    for l in range(1, 17):
        si = nrcodes16[l-1]
        if si == 0:
            hd.mincode[l] = -1
            hd.maxcode[l] = -1
            hd.valptr[l] = -1
        else:
            hd.valptr[l] = k
            hd.mincode[l] = code
            code += si - 1
            hd.maxcode[l] = code
            code += 1
            k += si
        code <<= 1

    hd.maxcode[0] = -1

    for i in range(1<<10):
        hd.look_sym[i] = <uint16_t>0xFFFF
        hd.look_len[i] = <uint8_t>0

    cdef int prefix, end, j
    code = 0
    k = 0
    for l in range(1, 17):
        si = nrcodes16[l-1]
        for i in range(si):
            if l <= 10:
                prefix = code << (10 - l)
                end = prefix + (1 << (10 - l))
                for j in range(prefix, end):
                    hd.look_sym[j] = <uint16_t>values[k]
                    hd.look_len[j] = <uint8_t>l
            code += 1
            k += 1
        code <<= 1


cdef HuffDec YDC_DEC
cdef HuffDec YAC_DEC
cdef HuffDec CDC_DEC
cdef HuffDec CAC_DEC

with nogil:
    _build_huffdec(&YDC_DEC, &STD_DC_LUMA_NR[0], 16, &STD_DC_LUMA_VAL[0], 12)
    _build_huffdec(&YAC_DEC, &STD_AC_LUMA_NR[0], 16, &STD_AC_LUMA_VAL[0], 162)
    _build_huffdec(&CDC_DEC, &STD_DC_CHROMA_NR[0], 16, &STD_DC_CHROMA_VAL[0], 12)
    _build_huffdec(&CAC_DEC, &STD_AC_CHROMA_NR[0], 16, &STD_AC_CHROMA_VAL[0], 162)


cdef uint16_t YDC_CODE[256]
cdef uint8_t  YDC_SIZE[256]
cdef uint16_t YAC_CODE[256]
cdef uint8_t  YAC_SIZE[256]
cdef uint16_t CDC_CODE[256]
cdef uint8_t  CDC_SIZE[256]
cdef uint16_t CAC_CODE[256]
cdef uint8_t  CAC_SIZE[256]

cdef void _build_canonical_enc(uint16_t* out_code, uint8_t* out_size,
                              const uint8_t* nrcodes16, const uint8_t* values, int vlen) nogil:
    cdef int i
    for i in range(256):
        out_code[i] = 0
        out_size[i] = 0
    cdef int code = 0
    cdef int k = 0
    cdef int l, n, sym
    for l in range(1, 17):
        n = nrcodes16[l-1]
        for i in range(n):
            sym = values[k]
            out_code[sym] = <uint16_t>code
            out_size[sym] = <uint8_t>l
            code += 1
            k += 1
        code <<= 1

with nogil:
    _build_canonical_enc(&YDC_CODE[0], &YDC_SIZE[0], &STD_DC_LUMA_NR[0], &STD_DC_LUMA_VAL[0], 12)
    _build_canonical_enc(&YAC_CODE[0], &YAC_SIZE[0], &STD_AC_LUMA_NR[0], &STD_AC_LUMA_VAL[0], 162)
    _build_canonical_enc(&CDC_CODE[0], &CDC_SIZE[0], &STD_DC_CHROMA_NR[0], &STD_DC_CHROMA_VAL[0], 12)
    _build_canonical_enc(&CAC_CODE[0], &CAC_SIZE[0], &STD_AC_CHROMA_NR[0], &STD_AC_CHROMA_VAL[0], 162)


cdef class _BW:
    cdef bytearray out
    cdef uint32_t acc
    cdef int nbits
    cdef int total_bits

    def __cinit__(self):
        self.out = bytearray()
        self.acc = 0
        self.nbits = 0
        self.total_bits = 0

    cdef inline void put_bits(self, uint32_t bits, int n) except *:
        if n <= 0:
            return
        if n > 32:
            raise ValueError("nbits too large")
        bits &= (<uint32_t>(1u << n) - 1u)
        self.acc = (self.acc << n) | bits
        self.nbits += n
        self.total_bits += n
        cdef int shift
        cdef uint8_t byte
        while self.nbits >= 8:
            shift = self.nbits - 8
            byte = <uint8_t>((self.acc >> shift) & 0xFFu)
            self.out.append(byte)
            if byte == 0xFF:
                self.out.append(0x00)
            self.nbits -= 8
            if self.nbits:
                self.acc &= (<uint32_t>(1u << self.nbits) - 1u)
            else:
                self.acc = 0

    cdef inline void flush_with_ones(self) except *:
        cdef int padn
        cdef uint32_t pad
        if self.nbits != 0:
            padn = 8 - self.nbits
            pad = (<uint32_t>(1u << padn) - 1u)
            self.put_bits(pad, padn)

    cdef inline tuple finish(self):
        return (bytes(self.out), int(self.total_bits))


cdef class _BR:
    cdef const uint8_t* data
    cdef Py_ssize_t nbytes
    cdef Py_ssize_t i
    cdef int valid_bits
    cdef int bits_read
    cdef uint32_t acc
    cdef int nbits
    cdef bint eof

    def __cinit__(self, bytes data, int valid_bits):
        self.data = <const uint8_t*>data
        self.nbytes = len(data)
        self.i = 0
        self.valid_bits = valid_bits
        self.bits_read = 0
        self.acc = 0
        self.nbits = 0
        self.eof = False

    cdef inline uint8_t _read_next_byte(self) except *:
        if self.i >= self.nbytes:
            self.eof = True
            return 0
        cdef uint8_t b = self.data[self.i]
        self.i += 1
        if b == 0xFF:
            if self.i < self.nbytes and self.data[self.i] == 0x00:
                self.i += 1
            else:
                self.eof = True
                return 0
        return b

    cdef inline void _ensure_bits(self, int n) except *:
        cdef uint8_t b
        while self.nbits < n:
            b = self._read_next_byte()
            self.acc = (self.acc << 8) | b
            self.nbits += 8

    cdef inline int get_bit(self) except *:
        cdef uint8_t b
        if self.bits_read + 1 > self.valid_bits:
            self.eof = True
            return 0
        if self.nbits < 1:
            b = self._read_next_byte()
            self.acc = (self.acc << 8) | b
            self.nbits += 8
        self.nbits -= 1
        self.bits_read += 1
        cdef int bit = <int>((self.acc >> self.nbits) & 1u)
        if self.nbits:
            self.acc &= (<uint32_t>(1u << self.nbits) - 1u)
        else:
            self.acc = 0
        return bit

    cdef inline uint32_t get_bits(self, int n) except *:
        if n <= 0:
            return 0
        if self.bits_read + n > self.valid_bits:
            self.eof = True
            return 0
        self._ensure_bits(n)
        cdef int shift = self.nbits - n
        cdef uint32_t v = (self.acc >> shift) & (<uint32_t>(1u << n) - 1u)
        self.nbits -= n
        self.bits_read += n
        if self.nbits:
            self.acc &= (<uint32_t>(1u << self.nbits) - 1u)
        else:
            self.acc = 0
        return v

    cdef inline uint32_t peek_bits(self, int n) except *:
        if n <= 0:
            return 0
        if self.bits_read + n > self.valid_bits:
            self.eof = True
            return 0
        self._ensure_bits(n)
        cdef int shift = self.nbits - n
        return (self.acc >> shift) & (<uint32_t>(1u << n) - 1u)

    cdef inline void drop_bits(self, int n) except *:
        if n <= 0:
            return
        if self.bits_read + n > self.valid_bits:
            self.eof = True
            return
        self._ensure_bits(n)
        self.nbits -= n
        self.bits_read += n
        if self.nbits:
            self.acc &= (<uint32_t>(1u << self.nbits) - 1u)
        else:
            self.acc = 0


cdef inline int _category(int v) nogil:
    cdef unsigned int av
    if v < 0:
        av = <unsigned int>(-v)
    else:
        av = <unsigned int>v
    if av == 0:
        return 0
    cdef int n = 0
    while av:
        av >>= 1
        n += 1
    return n

cdef inline void _value_bits(int v, int* size, uint32_t* bits) nogil:
    cdef int s = _category(v)
    size[0] = s
    if s == 0:
        bits[0] = 0
        return
    if v >= 0:
        bits[0] = <uint32_t>v
    else:
        bits[0] = <uint32_t>(v - 1 + (1 << s))

cdef inline int _bits_to_value(int size, uint32_t bits) nogil:
    if size <= 0:
        return 0
    cdef uint32_t msb = 1u << (size - 1)
    if bits & msb:
        return <int>bits
    return <int>bits - ((1 << size) - 1)


cdef inline int _decode_symbol(_BR br, HuffDec* hd) except *:
    cdef int remaining = br.valid_bits - br.bits_read
    cdef uint32_t v
    cdef uint8_t l
    cdef int code = 0
    cdef int ll
    cdef int idx

    if remaining >= 10:
        v = br.peek_bits(10)
        l = hd.look_len[v]
        if l != 0:
            br.drop_bits(l)
            return <int>hd.look_sym[v]

    code = 0
    for ll in range(1, 17):
        code = (code << 1) | br.get_bit()
        if hd.maxcode[ll] >= 0 and code <= hd.maxcode[ll]:
            idx = hd.valptr[ll] + (code - hd.mincode[ll])
            if idx < 0 or idx >= hd.huffval_len:
                raise ValueError("invalid Huffman decode index")
            return <int>hd.huffval[idx]
    raise ValueError("invalid Huffman code")


cdef inline void _subsampling_params(str subsampling, int* mcu_h, int* mcu_w, int* yh, int* yw) except *:
    if subsampling == "444":
        mcu_h[0] = 8;  mcu_w[0] = 8;  yh[0] = 1;  yw[0] = 1
    elif subsampling == "422":
        mcu_h[0] = 8;  mcu_w[0] = 16; yh[0] = 1;  yw[0] = 2
    elif subsampling == "420":
        mcu_h[0] = 16; mcu_w[0] = 16; yh[0] = 2;  yw[0] = 2
    else:
        raise ValueError(f"Unsupported subsampling: {subsampling}")


cdef inline int _encode_block(_BW bw,
                             int16_t* blk64,
                             int prev_dc,
                             uint16_t* dc_code, uint8_t* dc_size,
                             uint16_t* ac_code, uint8_t* ac_size) except *:
    cdef int k, run, v
    cdef int rs
    cdef int dc = <int>blk64[ZIGZAG_64[0]]
    cdef int diff = dc - prev_dc
    cdef int sz
    cdef uint32_t amp

    _value_bits(diff, &sz, &amp)

    if dc_size[sz] == 0:
        raise ValueError("undefined DC symbol")
    bw.put_bits(dc_code[sz], dc_size[sz])
    if sz:
        bw.put_bits(amp, sz)

    run = 0
    for k in range(1, 64):
        v = <int>blk64[ZIGZAG_64[k]]
        if v == 0:
            run += 1
            continue

        while run >= 16:
            if ac_size[0xF0] == 0:
                raise ValueError("undefined AC symbol")
            bw.put_bits(ac_code[0xF0], ac_size[0xF0])
            run -= 16

        _value_bits(v, &sz, &amp)
        rs = (run << 4) | sz
        if ac_size[rs] == 0:
            raise ValueError("undefined AC symbol")
        bw.put_bits(ac_code[rs], ac_size[rs])
        if sz:
            bw.put_bits(amp, sz)
        run = 0

    if run > 0:
        if ac_size[0x00] == 0:
            raise ValueError("undefined EOB symbol")
        bw.put_bits(ac_code[0x00], ac_size[0x00])

    return dc


cdef inline int _decode_block(_BR br,
                             HuffDec* dc_dec,
                             HuffDec* ac_dec,
                             int prev_dc,
                             int16_t* out64) except *:
    cdef int i
    for i in range(64):
        out64[i] = 0

    cdef int dc_sz = _decode_symbol(br, dc_dec)
    if dc_sz < 0 or dc_sz > 11:
        raise ValueError("invalid DC size")
    cdef uint32_t dc_bits = 0
    if dc_sz:
        dc_bits = br.get_bits(dc_sz)
    cdef int dc_diff = _bits_to_value(dc_sz, dc_bits)
    cdef int dc = prev_dc + dc_diff
    out64[0] = <int16_t>dc

    if br.eof:
        return dc

    cdef int k = 1
    cdef int rs, run, sz
    cdef uint32_t bits
    cdef int val

    while k < 64:
        rs = _decode_symbol(br, ac_dec)
        if br.eof:
            break
        if rs == 0x00:
            break
        if rs == 0xF0:
            k += 16
            if k > 64:
                raise ValueError("ZRL overflow")
            continue
        run = (rs >> 4) & 0xF
        sz  = rs & 0xF
        k += run
        if k >= 64:
            raise ValueError("AC run overflow")
        bits = 0
        if sz:
            bits = br.get_bits(sz)
        val = _bits_to_value(sz, bits)
        out64[ZIGZAG_64[k]] = <int16_t>val
        k += 1

    return dc


def huff_encode_component_stream(str comp,
                                 cnp.ndarray Y_q,
                                 cnp.ndarray Cb_q,
                                 cnp.ndarray Cr_q,
                                 int Hp,
                                 int Wp,
                                 str subsampling):
    """Cython backend: encode one component stream.

    Y_q, Cb_q, Cr_q: (N,8,8) int16 arrays
    Returns (bytes, valid_bits)
    """
    if comp not in ("Y", "Cb", "Cr"):
        raise ValueError("comp must be Y/Cb/Cr")

    cdef int mcu_h, mcu_w, yh, yw
    _subsampling_params(subsampling, &mcu_h, &mcu_w, &yh, &yw)

    cdef int mcu_rows = Hp // mcu_h
    cdef int mcu_cols = Wp // mcu_w

    cdef int bwY = Wp // 8
    cdef int bwC
    cdef int bhC
    if subsampling == "444":
        bwC = bwY
        bhC = Hp // 8
    elif subsampling == "422":
        bwC = (Wp // 2) // 8
        bhC = Hp // 8
    else:
        bwC = (Wp // 2) // 8
        bhC = (Hp // 2) // 8

    cdef uint16_t* dc_code
    cdef uint8_t*  dc_size
    cdef uint16_t* ac_code
    cdef uint8_t*  ac_size

    if comp == "Y":
        dc_code = &YDC_CODE[0]; dc_size = &YDC_SIZE[0]
        ac_code = &YAC_CODE[0]; ac_size = &YAC_SIZE[0]
    else:
        dc_code = &CDC_CODE[0]; dc_size = &CDC_SIZE[0]
        ac_code = &CAC_CODE[0]; ac_size = &CAC_SIZE[0]

    if Y_q.dtype != np.int16 or Cb_q.dtype != np.int16 or Cr_q.dtype != np.int16:
        raise ValueError("quant blocks must be int16")

    cdef cnp.int16_t[:, :, :] Yv = Y_q
    cdef cnp.int16_t[:, :, :] Cbv = Cb_q
    cdef cnp.int16_t[:, :, :] Crv = Cr_q

    cdef _BW bw = _BW()
    cdef int prev_dc = 0

    cdef int my, mx, dy, dx
    cdef int by, bx, yi
    cdef int ci

    for my in range(mcu_rows):
        for mx in range(mcu_cols):
            for dy in range(yh):
                for dx in range(yw):
                    by = my * yh + dy
                    bx = mx * yw + dx
                    yi = by * bwY + bx
                    if comp == "Y":
                        prev_dc = _encode_block(bw, &Yv[yi, 0, 0], prev_dc, dc_code, dc_size, ac_code, ac_size)

            ci = my * bwC + mx
            if comp == "Cb":
                prev_dc = _encode_block(bw, &Cbv[ci, 0, 0], prev_dc, dc_code, dc_size, ac_code, ac_size)
            elif comp == "Cr":
                prev_dc = _encode_block(bw, &Crv[ci, 0, 0], prev_dc, dc_code, dc_size, ac_code, ac_size)

    bw.flush_with_ones()
    return bw.finish()


def huff_decode_component_stream_into_blocks(str comp,
                                             bytes data,
                                             int valid_bits,
                                             int Hp,
                                             int Wp,
                                             str subsampling,
                                             cnp.ndarray Y_q_out,
                                             cnp.ndarray Cb_q_out,
                                             cnp.ndarray Cr_q_out):
    """Cython backend: decode one component stream into provided block arrays.

    Returns True if the bitstream ran out (br.eof) before all expected blocks
    were decoded (remaining blocks stay zero-filled), False otherwise.
    """
    if comp not in ("Y", "Cb", "Cr"):
        raise ValueError("comp must be Y/Cb/Cr")

    cdef int mcu_h, mcu_w, yh, yw
    _subsampling_params(subsampling, &mcu_h, &mcu_w, &yh, &yw)

    cdef int mcu_rows = Hp // mcu_h
    cdef int mcu_cols = Wp // mcu_w

    cdef int bwY = Wp // 8
    cdef int bwC
    if subsampling == "444":
        bwC = bwY
    elif subsampling == "422":
        bwC = (Wp // 2) // 8
    else:
        bwC = (Wp // 2) // 8

    if Y_q_out.dtype != np.int16 or Cb_q_out.dtype != np.int16 or Cr_q_out.dtype != np.int16:
        raise ValueError("output quant blocks must be int16")

    cdef cnp.int16_t[:, :, :] Yv = Y_q_out
    cdef cnp.int16_t[:, :, :] Cbv = Cb_q_out
    cdef cnp.int16_t[:, :, :] Crv = Cr_q_out

    cdef HuffDec* dc_dec
    cdef HuffDec* ac_dec
    if comp == "Y":
        dc_dec = &YDC_DEC
        ac_dec = &YAC_DEC
    else:
        dc_dec = &CDC_DEC
        ac_dec = &CAC_DEC

    cdef _BR br = _BR(data, valid_bits)
    cdef int prev_dc = 0

    cdef int my, mx, dy, dx
    cdef int by, bx, yi
    cdef int ci

    for my in range(mcu_rows):
        for mx in range(mcu_cols):
            for dy in range(yh):
                for dx in range(yw):
                    by = my * yh + dy
                    bx = mx * yw + dx
                    yi = by * bwY + bx
                    if comp == "Y":
                        prev_dc = _decode_block(br, dc_dec, ac_dec, prev_dc, &Yv[yi, 0, 0])
                        if br.eof:
                            return True

            ci = my * bwC + mx
            if comp == "Cb":
                prev_dc = _decode_block(br, dc_dec, ac_dec, prev_dc, &Cbv[ci, 0, 0])
                if br.eof:
                    return True
            elif comp == "Cr":
                prev_dc = _decode_block(br, dc_dec, ac_dec, prev_dc, &Crv[ci, 0, 0])
                if br.eof:
                    return True

    return False
