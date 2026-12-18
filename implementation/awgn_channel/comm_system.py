"""Digital link: polar encoding, 4-QAM, AWGN channel, demapping, and SCL decoding.

Input: bytes to send, channel SNR, code rate.
Output: received bytes and the CRC result of each codeword.
"""

import os
from dataclasses import dataclass

import numpy as np
import torch

from sionna.phy.mapping import Constellation, Mapper, Demapper
from sionna.phy.fec.polar import Polar5GEncoder
from sionna.phy.fec.polar.decoding import Polar5GDecoder

from implementation.channel_coding.polar import polar5g_encode, polar5g_decode, polar5g_decode_with_crc
from implementation.awgn_channel.modulation import (
    MODULATION_ORDER, constellation_map, awgn_channel, constellation_demap,
)


def _resolve_device(device: str) -> torch.device:
    """Resolve device string to torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device not in ("cpu", "cuda") and not device.startswith("cuda:"):
        raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'cuda:<N>', got '{device}'")
    return torch.device(device)


def _binary_entropy_bits(p: float) -> float:
    """Binary entropy H_b(p) [bits]."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


@dataclass
class HARQResult:
    """Result of CommSystem.transmit_harq() / UEPChannelSet.transmit_groups_harq()."""
    rx_bytes: bytes
    crc_pass: np.ndarray
    n_codewords: int
    retransmitted_codewords: int
    retransmission_rounds: int
    round_n_active: list
    round_n_fail: list
    codeword_order: np.ndarray


class CommSystem:
    """Polar5G + QAM Constellation + AWGN communication system."""

    def __init__(
        self,
        K: int = 64,
        N: int = 128,
        list_size: int = 8,
        snr_db: float = 0.0,
        modulation: str = "4QAM",
        device: str = "auto",
    ):
        if modulation not in MODULATION_ORDER:
            raise ValueError(f"modulation must be one of {list(MODULATION_ORDER)}, got '{modulation}'")

        bps = MODULATION_ORDER[modulation]

        if N % bps != 0:
            raise ValueError(f"N={N} must be divisible by bits-per-symbol={bps} for {modulation}")

        self.K = K
        self.N = N
        self.modulation = modulation
        self.bps = bps
        self.snr_db = snr_db
        self.device = _resolve_device(device)

        self.no = 1.0 / (10 ** (snr_db / 10.0))

        self.encoder = Polar5GEncoder(K, N)

        is_cpu = (self.device.type == "cpu")
        _env_cpu = os.environ.get('POLAR_CPU_DECODER') == '1'
        _use_cpu_decoder = is_cpu or (N >= 512) or _env_cpu
        if _use_cpu_decoder:
            if not is_cpu and not _env_cpu:
                print(f"[CommSystem] N={N}>=512: using the CPU decoder (recommended by Sionna)")
            self.decoder = Polar5GDecoder(
                self.encoder, dec_type="SCL", list_size=list_size, cpu_only=True,
                return_crc_status=True,
            )
        else:
            try:
                self.decoder = Polar5GDecoder(
                    self.encoder, dec_type="SCL", list_size=list_size, cpu_only=False,
                    return_crc_status=True,
                )
            except Exception as exc:
                print(f"[CommSystem] GPU decoder init failed ({exc}); using cpu_only=True")
                self.decoder = Polar5GDecoder(
                    self.encoder, dec_type="SCL", list_size=list_size, cpu_only=True,
                    return_crc_status=True,
                )

        constellation = Constellation("qam", num_bits_per_symbol=bps)
        self.mapper   = Mapper(constellation=constellation)
        self.demapper = Demapper("app", constellation=constellation)


    def _bytes_to_block_bits(self, data: bytes):
        """bytes -> (n_blocks, K) float32 bit tensor + number of original bits before padding."""
        bits_np = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        n_bits = len(bits_np)

        pad = (-n_bits) % self.K
        if pad > 0:
            bits_np = np.concatenate([bits_np, np.zeros(pad, dtype=np.uint8)])

        n_blocks = len(bits_np) // self.K
        bits_t = torch.from_numpy(
            bits_np.reshape(n_blocks, self.K).astype(np.float32)
        ).to(self.device)
        return bits_t, n_bits

    def _block_bits_to_bytes(self, bits_hat: torch.Tensor, n_bits: int) -> bytes:
        """(n_blocks, K) decoded bit tensor -> bytes after removing the padding."""
        decoded_bits = bits_hat.detach().cpu().numpy().astype(np.uint8).reshape(-1)
        rx_bits = decoded_bits[:n_bits]
        return np.packbits(rx_bits).tobytes()

    def _encode_map_channel_demap(self, bits_t: torch.Tensor) -> torch.Tensor:
        """(batch, K) information bits -> (batch, N) LLRs after encode -> map -> AWGN -> demap."""
        cwd  = polar5g_encode(bits_t, self.encoder)
        syms = constellation_map(cwd, self.mapper)
        rx   = awgn_channel(syms, self.no)
        return constellation_demap(rx, self.no, self.demapper, self.device)

    def transmit(self, data: bytes) -> bytes:
        """Transmit bytes through the coded AWGN channel."""
        if len(data) == 0:
            return data

        bits_t, n_bits = self._bytes_to_block_bits(data)
        llrs = self._encode_map_channel_demap(bits_t)
        dec  = polar5g_decode(llrs, self.decoder)
        return self._block_bits_to_bytes(dec, n_bits)

    def transmit_harq(self, data: bytes, max_retransmissions: int = 3,
                       fail_ratio_threshold: float = 0.0) -> HARQResult:
        """Per-codeword CRC check + HARQ with Chase combining."""
        return self.transmit_harq_trace(data, max_retransmissions, fail_ratio_threshold)[-1]

    def transmit_harq_trace(self, data: bytes, max_retransmissions: int = 3,
                             fail_ratio_threshold: float = 0.0) -> list:
        """Runs the same single simulation as transmit_harq() but keeps a snapshot of each round from round 0 to
        the end (for sweeps over the number of retransmissions: one noise realization continues, and the state
        after round k can be taken for each k)."""
        if len(data) == 0:
            return [HARQResult(data, np.array([], dtype=bool), 0, 0, 0, [], [],
                                np.array([], dtype=int))]

        bits_t, n_bits = self._bytes_to_block_bits(data)
        n_blocks = bits_t.shape[0]

        llr_accum = None
        bits_hat  = None
        crc_pass  = np.zeros(n_blocks, dtype=bool)
        round_n_active, round_n_fail = [], []

        active = np.arange(n_blocks)
        rounds = 0
        retransmitted = 0
        trace = []
        while True:
            llr_new = self._encode_map_channel_demap(bits_t[active])
            if llr_accum is None:
                llr_accum = torch.zeros(n_blocks, self.N, device=llr_new.device, dtype=llr_new.dtype)
                bits_hat  = torch.zeros(n_blocks, self.K, device=llr_new.device, dtype=bits_t.dtype)
            llr_accum[active] += llr_new
            dec_bits, dec_crc = polar5g_decode_with_crc(llr_accum[active], self.decoder)
            bits_hat[active] = dec_bits.to(bits_hat.device)
            crc_pass[active] = dec_crc.detach().cpu().numpy()

            round_n_active.append(len(active))
            round_n_fail.append(int((~crc_pass[active]).sum()))

            rx_bytes_k = self._block_bits_to_bytes(bits_hat, n_bits)
            trace.append(HARQResult(rx_bytes_k, crc_pass.copy(), n_blocks, retransmitted, rounds,
                                     list(round_n_active), list(round_n_fail), np.arange(n_blocks)))

            fail_ratio = 1.0 - crc_pass.mean()
            failed = np.where(~crc_pass)[0]
            if (rounds >= max_retransmissions or fail_ratio <= fail_ratio_threshold
                    or len(failed) == 0):
                break
            retransmitted += len(failed)
            active = failed
            rounds += 1

        return trace

    def feedback_symbols(self, info_bits: float) -> int:
        """Number of symbols needed to send info_bits of feedback over this channel (snr_db), assuming perfect
        entropy coding and capacity-achieving channel coding."""
        if info_bits <= 0:
            return 0
        snr_lin = 10 ** (self.snr_db / 10.0)
        cap = np.log2(1.0 + snr_lin)
        return int(np.ceil(info_bits / cap))


class UEPChannelSet:
    """Multi-level channel coding system for V3 UEP."""

    def __init__(
        self,
        blocklength: int = 512,
        code_rates: tuple = (0.25, 0.5, 0.75),
        list_size: int = 8,
        snr_db: float = 0.0,
        modulation: str = "4QAM",
        device: str = "auto",
        fail_ratio_thresholds: tuple = (0.01, 0.05, 0.15),
        max_retransmissions: int = 3,
    ):
        if len(fail_ratio_thresholds) != len(code_rates):
            raise ValueError(
                f"length of fail_ratio_thresholds ({len(fail_ratio_thresholds)}) "
                f"must equal the length of code_rates ({len(code_rates)})."
            )
        if any(a > b for a, b in zip(fail_ratio_thresholds, fail_ratio_thresholds[1:])):
            raise ValueError(
                "fail_ratio_thresholds must be non-decreasing "
                "(tier 0 = most important = lowest threshold)."
            )

        self.blocklength = blocklength
        self.code_rates = list(code_rates)
        self.snr_db = snr_db
        self.fail_ratio_thresholds = list(fail_ratio_thresholds)
        self.max_retransmissions = max_retransmissions
        N = blocklength
        self.channels = [
            CommSystem(
                K=round(N * cr),
                N=N,
                list_size=list_size,
                snr_db=snr_db,
                modulation=modulation,
                device=device,
            )
            for cr in code_rates
        ]

    def transmit_groups(self, groups: list) -> list:
        """Transmits each group with the CommSystem of its tier."""
        return [ch.transmit(g) for ch, g in zip(self.channels, groups)]

    def transmit_groups_harq(self, groups: list, max_retransmissions: int = None,
                              fail_ratio_thresholds: list = None) -> list:
        """Transmits each group with CommSystem.transmit_harq() of its tier."""
        traces = self.transmit_groups_harq_trace(groups, max_retransmissions, fail_ratio_thresholds)
        return [t[-1] for t in traces]

    def transmit_groups_harq_trace(self, groups: list, max_retransmissions: int = None,
                                    fail_ratio_thresholds: list = None) -> list:
        """Transmits each group with CommSystem.transmit_harq_trace() of its tier."""
        max_retransmissions = (self.max_retransmissions if max_retransmissions is None
                                else max_retransmissions)
        fail_ratio_thresholds = (self.fail_ratio_thresholds if fail_ratio_thresholds is None
                                  else fail_ratio_thresholds)
        return [
            ch.transmit_harq_trace(g, max_retransmissions=max_retransmissions,
                                    fail_ratio_threshold=thr)
            for ch, g, thr in zip(self.channels, groups, fail_ratio_thresholds)
        ]

    def __repr__(self):
        tiers = ", ".join(
            f"rate={cr}(K={round(self.blocklength*cr)})"
            for cr in self.code_rates
        )
        return f"UEPChannelSet(N={self.blocklength}, SNR={self.snr_db:.1f}dB, tiers=[{tiers}])"
