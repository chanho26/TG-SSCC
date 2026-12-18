"""Source-coding schemes in the common method interface of the experiments.

Input: image, relevance, rate budget.
Output: bitstream (split into protection tiers for UEP) and decoded image.
"""

import copy
import struct

import numpy as np

from utils.images_utils import find_uniform_quality_for_target_bits
from implementation.source_coding.rate_allocation import (
    attention_map_to_quality_map,
    attention_map_to_quality_map_waterfilling,
)
import implementation.source_coding.AttentionJPEGV2 as AttentionJPEGV2
import implementation.source_coding.AttentionJPEGV3 as AttentionJPEGV3
import implementation.source_coding.AttentionJPEGV4 as AttentionJPEGV4
import implementation.source_coding.AttentionJPEG as AttentionJPEG
import implementation.source_coding.MyJPEG as MyJPEG
from implementation.source_coding.quality_map_codec import encode_quality_map, decode_quality_map


JPEG_FIXED_HEADER_BITS = 4576
SOF0_FIXED_HEADER_BITS = 120


class BaseCompressionMethod:
    """Interface for a compression method used in `CompressionExperiment`."""

    name: str
    display_name: str

    def encode(self, img_array: np.ndarray, attention_rollout: np.ndarray,
               H: int, W: int, context: dict | None = None) -> dict:
        """Encode image and return a payload dict."""
        raise NotImplementedError

    def decode(self, payload: dict) -> np.ndarray:
        """Decode payload → (H, W, 3) uint8 RGB."""
        raise NotImplementedError

    def count_bits(self, payload: dict) -> int:
        """Return total entropy-coded bits in payload."""
        raise NotImplementedError


class AttentionJPEGV2Method(BaseCompressionMethod):
    """Patch-based variable quality JPEG using DeiT 14×14 attention (V2)."""

    name = "attentionv2_compressed"
    display_name = "AttentionJPEG V2 (patch-based)"

    def __init__(
        self,
        opt: bool = True,
        r_total: float = 0.08,
        use_attn_interp: bool = True,
        quality_min: int = 20,
        quality_max: int = 30,
        attn_threshold: float = 0.0055,
        keep_top_frac: float = 0.5,
        quality_degrade_blk1: int = 80,
        store_qcoeffs_debug: bool = False,
        attn_power: float = 1.0,
    ):
        self.opt = opt
        self.use_attn_interp = use_attn_interp
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.attn_threshold = attn_threshold
        self.keep_top_frac = keep_top_frac
        self.quality_degrade_blk1 = quality_degrade_blk1
        self.store_qcoeffs_debug = store_qcoeffs_debug
        if opt:
            self._codec = AttentionJPEGV3.make_jpeg_codec(R_total=r_total, attn_power=attn_power)
        else:
            self._codec = AttentionJPEGV2.make_jpeg_codec()

    def encode(self, img_array, attention_rollout, H, W, context=None):
        if self.opt:
            return self._codec.encode(img_array, attn_14x14=attention_rollout, use_interp=self.use_attn_interp)
        return self._codec.encode(
            img_array,
            attn_14x14=attention_rollout,
            threshold=self.attn_threshold,
            keep_top_frac=self.keep_top_frac,
            quality_keep_low=self.quality_min,
            quality_keep_high=self.quality_max,
            quality_degrade_blk1=self.quality_degrade_blk1,
            store_qcoeffs_debug=self.store_qcoeffs_debug,
        )

    def decode(self, payload):
        return self._codec.decode(payload)

    def count_bits(self, payload):
        img_bits = sum(
            s["bits"]
            for patch in payload["patches"]
            for s in patch.get("streams", {}).values()
        )
        qmap_bits = (2 + len(encode_quality_map(payload))) * 8
        return img_bits + qmap_bits

    def to_bitstream(self, payload):
        qmap = encode_quality_map(payload)
        img  = b"".join(
            patch["streams"][ch]["bytes"]
            for patch in payload["patches"]
            for ch in ["Y", "Cb", "Cr"]
            if ch in patch.get("streams", {})
        )
        return struct.pack(">H", len(qmap)) + qmap + img

    def from_bitstream(self, payload, received):
        qmap_len   = struct.unpack(">H", received[:2])[0]
        qmap_bytes = received[2:2 + qmap_len]
        img_bytes  = received[2 + qmap_len:]

        H, W = payload["orig_hw"]
        qmap = decode_quality_map(qmap_bytes, H, W)

        payload_rx = copy.deepcopy(payload)
        payload_rx["keep_block_q"] = qmap["keep_block_q"]
        for p in range(196):
            if not qmap["keep_mask"][p]:
                q = int(qmap["degrade_q"][p])
                payload_rx["patches"][p]["q"]       = q
                payload_rx["patches"][p]["q_codec"] = q

        offset = 0
        for patch in payload_rx["patches"]:
            for ch in ["Y", "Cb", "Cr"]:
                if ch in patch.get("streams", {}):
                    n = len(patch["streams"][ch]["bytes"])
                    patch["streams"][ch]["bytes"] = img_bytes[offset:offset + n]
                    offset += n
        return payload_rx


    def _uep_patch_groups(self, payload, n_tiers: int = 3) -> list:
        R = np.asarray(payload["R_patch"])
        sorted_idx = np.argsort(R)[::-1]
        n = len(sorted_idx)
        size = n // n_tiers
        groups = [sorted_idx[i * size:(i + 1) * size].tolist() for i in range(n_tiers)]
        groups[-1].extend(sorted_idx[n_tiers * size:].tolist())
        return groups

    def to_bitstream_groups(self, payload, n_tiers: int = 3) -> list:
        groups = self._uep_patch_groups(payload, n_tiers)
        patches = payload["patches"]
        result = []
        for idx_list in groups:
            parts = []
            for p in idx_list:
                patch = patches[p]
                for ch in ["Y", "Cb", "Cr"]:
                    if ch in patch.get("streams", {}):
                        parts.append(patch["streams"][ch]["bytes"])
            result.append(b"".join(parts))
        return result

    def from_bitstream_groups(self, payload, received_groups: list) -> dict:
        n_tiers = len(received_groups)
        groups = self._uep_patch_groups(payload, n_tiers)
        payload_rx = copy.deepcopy(payload)
        for idx_list, received in zip(groups, received_groups):
            offset = 0
            for p in idx_list:
                patch = payload_rx["patches"][p]
                for ch in ["Y", "Cb", "Cr"]:
                    if ch in patch.get("streams", {}):
                        n = len(patch["streams"][ch]["bytes"])
                        patch["streams"][ch]["bytes"] = received[offset:offset + n]
                        offset += n
        return payload_rx


class AttentionJPEGV3Method(BaseCompressionMethod):
    """V3 codec that decides keep/degrade automatically by unified water-filling."""

    name = "attentionv3_compressed"
    display_name = "AttentionJPEG V3 (water-filling keep/degrade)"

    def __init__(self, R_total: float = 0.08, use_attn_interp: bool = True, attn_power: float = 1.0):
        self.R_total = R_total
        self.use_attn_interp = use_attn_interp
        self._codec = AttentionJPEGV3.make_jpeg_codec(R_total=R_total, attn_power=attn_power)

    @property
    def params(self):
        return {"R_total": self.R_total}

    def encode(self, img_array, attention_rollout, H, W, context=None):
        return self._codec.encode(img_array, attn_14x14=attention_rollout, use_interp=self.use_attn_interp)

    def decode(self, payload, patch_decode_fail=None):
        return self._codec.decode(payload, patch_decode_fail=patch_decode_fail)

    def count_bits(self, payload):
        img_bits = sum(
            s["bits"]
            for patch in payload["patches"]
            for s in patch.get("streams", {}).values()
        )
        qmap_bits = (2 + len(encode_quality_map(payload))) * 8
        return img_bits + qmap_bits


    def to_qmap_bytes(self, payload) -> bytes:
        """Returns only the quality-map bytes (raw, before channel coding)."""
        qmap = encode_quality_map(payload)
        return struct.pack(">H", len(qmap)) + qmap

    def to_img_bitstream(self, payload) -> bytes:
        """Returns only the image data bytes (without the qmap)."""
        return b"".join(
            patch["streams"][ch]["bytes"]
            for patch in payload["patches"]
            for ch in ["Y", "Cb", "Cr"]
            if ch in patch.get("streams", {})
        )

    def from_split_bitstream(self, payload, rx_qmap_bytes: bytes,
                              rx_img_bytes: bytes) -> dict:
        """Rebuilds the payload from separately received qmap / img."""
        payload_rx = copy.deepcopy(payload)
        self._apply_qmap_to_payload(payload_rx, rx_qmap_bytes)
        offset = 0
        for patch in payload_rx["patches"]:
            for ch in ["Y", "Cb", "Cr"]:
                if ch in patch.get("streams", {}):
                    n = len(patch["streams"][ch]["bytes"])
                    patch["streams"][ch]["bytes"] = rx_img_bytes[offset:offset + n]
                    offset += n
        return payload_rx

    def _apply_qmap_to_payload(self, payload_rx: dict,
                                rx_qmap_bytes: bytes) -> None:
        """Applies the received qmap bytes to the payload in place."""
        H, W = payload_rx["orig_hw"]
        qmap_len  = struct.unpack(">H", rx_qmap_bytes[:2])[0]
        qmap_data = rx_qmap_bytes[2:2 + qmap_len]
        qmap = decode_quality_map(qmap_data, H, W)
        payload_rx["keep_block_q"] = qmap["keep_block_q"]

        keep_mask = qmap["keep_mask"]
        patch_q   = np.zeros(196, dtype=np.uint8)
        for p in range(196):
            if keep_mask[p]:
                patch_q[p] = max(1, int(np.round(qmap["keep_block_q"][p].mean())))
            else:
                q = int(qmap["degrade_q"][p])
                payload_rx["patches"][p]["q"]       = q
                payload_rx["patches"][p]["q_codec"] = q
                patch_q[p] = q
        payload_rx["attn_v2"]["keep_mask_196"]  = keep_mask
        payload_rx["attn_v2"]["patch_q_196_u8"] = patch_q


    def to_bitstream(self, payload):
        qmap = encode_quality_map(payload)
        img  = b"".join(
            patch["streams"][ch]["bytes"]
            for patch in payload["patches"]
            for ch in ["Y", "Cb", "Cr"]
            if ch in patch.get("streams", {})
        )
        return struct.pack(">H", len(qmap)) + qmap + img

    def from_bitstream(self, payload, received):
        qmap_len  = struct.unpack(">H", received[:2])[0]
        img_bytes = received[2 + qmap_len:]
        payload_rx = copy.deepcopy(payload)
        self._apply_qmap_to_payload(payload_rx, received[:2 + qmap_len])
        offset = 0
        for patch in payload_rx["patches"]:
            for ch in ["Y", "Cb", "Cr"]:
                if ch in patch.get("streams", {}):
                    n = len(patch["streams"][ch]["bytes"])
                    patch["streams"][ch]["bytes"] = img_bytes[offset:offset + n]
                    offset += n
        return payload_rx


    def _uep_patch_groups(self, payload, n_tiers: int = 3) -> list:
        """Splits the patches into n_tiers groups by descending R_patch quantiles."""
        R = np.asarray(payload["R_patch"])
        sorted_idx = np.argsort(R)[::-1]
        n = len(sorted_idx)
        size = n // n_tiers
        groups = [sorted_idx[i * size:(i + 1) * size].tolist() for i in range(n_tiers)]
        groups[-1].extend(sorted_idx[n_tiers * size:].tolist())
        return groups

    def to_bitstream_groups(self, payload, n_tiers: int = 3) -> list:
        """Splits the bitstream into n_tiers groups by R_patch quantiles."""
        groups = self._uep_patch_groups(payload, n_tiers)
        patches = payload["patches"]
        result = []
        for idx_list in groups:
            parts = []
            for p in idx_list:
                patch = patches[p]
                for ch in ["Y", "Cb", "Cr"]:
                    if ch in patch.get("streams", {}):
                        parts.append(patch["streams"][ch]["bytes"])
            result.append(b"".join(parts))
        return result

    def from_bitstream_groups(self, payload, received_groups: list) -> dict:
        """Restores n_tiers received byte groups into the payload."""
        n_tiers = len(received_groups)
        groups = self._uep_patch_groups(payload, n_tiers)
        payload_rx = copy.deepcopy(payload)
        for idx_list, received in zip(groups, received_groups):
            offset = 0
            for p in idx_list:
                patch = payload_rx["patches"][p]
                for ch in ["Y", "Cb", "Cr"]:
                    if ch in patch.get("streams", {}):
                        n = len(patch["streams"][ch]["bytes"])
                        patch["streams"][ch]["bytes"] = received[offset:offset + n]
                        offset += n
        return payload_rx


class AttentionJPEGV4Method(BaseCompressionMethod):
    """V3 variant with SOF0(H,W) + RSTn marker framing."""

    name = "attentionv4_std_header"
    display_name = "AttentionJPEG V4 (SOF0+RSTn)"

    def __init__(self, R_total: float = 0.08, use_attn_interp: bool = True,
                 attn_power: float = 1.0, use_rst_marker: bool = True):
        self.R_total = R_total
        self.use_attn_interp = use_attn_interp
        self.use_rst_marker = use_rst_marker
        self._codec = AttentionJPEGV4.make_jpeg_codec(
            R_total=R_total, attn_power=attn_power, use_rst_marker=use_rst_marker)

    @property
    def params(self):
        return {"R_total": self.R_total, "use_rst_marker": self.use_rst_marker}

    def encode(self, img_array, attention_rollout, H, W, context=None):
        return self._codec.encode(img_array, attn_14x14=attention_rollout,
                                   use_interp=self.use_attn_interp)

    def decode(self, payload, patch_decode_fail=None):
        """Decoding without a channel (with the oracle); reuses V3 since the payload structure is the same."""
        v2_payload = dict(payload)
        v2_payload["kind"] = "attn_jpeg_v2_patchwise"
        return AttentionJPEGV2.jpeg_decode_v2_patchwise(v2_payload, patch_decode_fail=patch_decode_fail)

    def count_bits(self, payload):
        img_bits = sum(s["bits"] for patch in payload["patches"]
                       for s in patch.get("streams", {}).values())
        qmap_bits = len(self.to_qmap_bytes(payload)) * 8
        sof0_bits = 4 * 8
        return img_bits + qmap_bits + sof0_bits + self.fixed_header_bits()

    def fixed_header_bits(self) -> int:
        """Fixed, image-independent header cost that needs to be negotiated once per session."""
        return JPEG_FIXED_HEADER_BITS + SOF0_FIXED_HEADER_BITS

    def to_sof0_bytes(self, payload) -> bytes:
        H, W = payload["orig_hw"]
        return struct.pack(">HH", int(H), int(W))

    def to_qmap_bytes(self, payload) -> bytes:
        qmap = encode_quality_map(payload)
        return struct.pack(">H", len(qmap)) + qmap

    def to_img_bitstream(self, payload) -> bytes:
        return AttentionJPEGV4.serialize_v4_img_bitstream(payload, self.use_rst_marker)

    def to_img_bitstream_groups(self, payload, n_tiers: int = 3) -> list:
        """Byte streams per UEP tier (len==n_tiers)."""
        return self._codec.to_img_bitstream_groups(payload, n_tiers=n_tiers)

    _SANE_HW_MAX = 4096

    def decode_from_wire(self, rx_sof0: bytes, rx_qmap: bytes, rx_img: bytes,
                          patch_decode_fail=None) -> np.ndarray:
        """Reconstructs RGB from the three received pieces only, without the oracle (original payload)."""
        H, W = struct.unpack(">HH", rx_sof0[:4])
        if not (0 < H <= self._SANE_HW_MAX and 0 < W <= self._SANE_HW_MAX):
            if patch_decode_fail is not None:
                patch_decode_fail[:] = True
            return np.full((224, 224, 3), 128, dtype=np.uint8)
        qmap_len = struct.unpack(">H", rx_qmap[:2])[0]
        qmap = decode_quality_map(rx_qmap[2:2 + qmap_len], H, W)
        return self._codec.decode_from_wire(
            rx_img, H, W, qmap["keep_mask"], qmap["keep_block_q"], qmap["degrade_q"],
            patch_decode_fail=patch_decode_fail)

    def decode_from_wire_groups(self, rx_sof0: bytes, rx_qmap: bytes, rx_img_groups: list,
                                 n_tiers: int = 3, patch_decode_fail=None) -> np.ndarray:
        """Reconstructs from rx_img_groups (len==n_tiers) received per UEP tier, without the oracle."""
        H, W = struct.unpack(">HH", rx_sof0[:4])
        if not (0 < H <= self._SANE_HW_MAX and 0 < W <= self._SANE_HW_MAX):
            if patch_decode_fail is not None:
                patch_decode_fail[:] = True
            return np.full((224, 224, 3), 128, dtype=np.uint8)
        qmap_len = struct.unpack(">H", rx_qmap[:2])[0]
        qmap = decode_quality_map(rx_qmap[2:2 + qmap_len], H, W)
        return self._codec.decode_from_wire_groups(
            rx_img_groups, H, W, qmap["keep_mask"], qmap["keep_block_q"], qmap["degrade_q"],
            n_tiers=n_tiers, patch_decode_fail=patch_decode_fail)


class AttentionJPEGV1Method(BaseCompressionMethod):
    """Block-adaptive quality JPEG using water-filling rate allocation (V1)."""

    name = "attention_compressed"
    display_name = "AttentionJPEG V1 (block water-filling)"

    def __init__(
        self,
        R_total: float = 1.0,
        match_rate: bool = False,
        reference_method_name: str | list = "attentionv3_compressed",
        use_attn_interp: bool = True,
        opt: bool = True,
        quality_min: int = 10,
        quality_max: int = 95,
        keep_top_frac: float = 0.5,
    ):
        self.R_total = R_total
        self.match_rate = match_rate
        if isinstance(reference_method_name, str):
            reference_method_name = [reference_method_name]
        self.reference_method_names = reference_method_name
        self.use_attn_interp = use_attn_interp
        self.opt = opt
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.keep_top_frac = keep_top_frac
        self._codec = AttentionJPEG.make_jpeg_codec()

    def _encode_at_r(self, img_array, attn, H, W, r):
        q_map = attention_map_to_quality_map_waterfilling(H, W, attn, R_total=r, use_interp=self.use_attn_interp)
        payload = self._codec.encode(img_array, quality_mcu=q_map)
        payload["_quality_map"] = q_map
        bits = sum(s["bits"] for s in payload["streams"].values())
        return payload, bits

    def _match_bits(self, img_array, attn, H, W, target_bits, n_iter=10):
        """Adaptive step search on R_total to match target_bits."""
        R = self.R_total
        step = 0.01

        payload, bits = self._encode_at_r(img_array, attn, H, W, R)
        best_payload, best_bits = payload, bits

        for _ in range(n_iter):
            if bits == target_bits:
                break

            direction = 1 if bits < target_bits else -1
            new_R = max(1e-4, min(2.0, R + direction * step))
            new_payload, new_bits = self._encode_at_r(img_array, attn, H, W, new_R)

            if abs(new_bits - target_bits) < abs(best_bits - target_bits):
                best_payload, best_bits = new_payload, new_bits

            if (bits < target_bits) != (new_bits < target_bits):
                step /= 2

            R, bits = new_R, new_bits

        return best_payload

    def encode(self, img_array, attention_rollout, H, W, context=None):
        if not self.opt:
            quality_map = attention_map_to_quality_map(
                H, W, attention_rollout,
                top_k_percent=self.keep_top_frac * 100,
                quality_min=self.quality_min,
                quality_max=self.quality_max,
            )
            payload = self._codec.encode(img_array, quality_mcu=quality_map)
            payload["_quality_map"] = quality_map
            return payload
        if self.match_rate:
            target_bits = 0
            if context:
                for _ref in self.reference_method_names:
                    ref_entry = context.get(_ref, {})
                    _cuse = ref_entry.get("channel_use", 0)
                    _ch   = ref_entry.get("channel_bits", 0)
                    _src  = ref_entry.get("total_bits", 0)
                    if _cuse > 0 and _ch > 0 and _src > 0:
                        code_rate = _src / _ch if _ch > 0 else 1.0
                        target_bits = int(_cuse * (1.0 / code_rate))
                    elif _src > 0:
                        target_bits = _src
                    if target_bits > 0:
                        break
            if target_bits > 0:
                return self._match_bits(img_array, attention_rollout, H, W, target_bits)
        quality_map = attention_map_to_quality_map_waterfilling(
            H, W, attention_rollout, R_total=self.R_total, use_interp=self.use_attn_interp
        )
        payload = self._codec.encode(img_array, quality_mcu=quality_map)
        payload["_quality_map"] = quality_map
        return payload

    def decode(self, payload):
        return self._codec.decode(payload)

    def count_bits(self, payload):
        return sum(s["bits"] for s in payload["streams"].values())

    def to_bitstream(self, payload):
        return b"".join(payload["streams"][ch]["bytes"] for ch in ["Y", "Cb", "Cr"])

    def from_bitstream(self, payload, received):
        payload_rx = copy.deepcopy(payload)
        offset = 0
        for ch in ["Y", "Cb", "Cr"]:
            n = len(payload["streams"][ch]["bytes"])
            payload_rx["streams"][ch]["bytes"] = received[offset:offset + n]
            offset += n
        return payload_rx


class RandomJPEGMethod(BaseCompressionMethod):
    """Block-adaptive JPEG with randomly permuted quality map (spatial baseline)."""

    name = "random_compressed"
    display_name = "Random JPEG (permuted quality)"

    REFERENCE_PRIORITY = [
        AttentionJPEGV3Method.name,
        AttentionJPEGV2Method.name,
        AttentionJPEGV1Method.name,
    ]

    def __init__(self):
        self._codec = AttentionJPEG.make_jpeg_codec()

    def encode(self, img_array, attention_rollout, H, W, context=None):
        q_map_src = None
        if context:
            for _ref in self.REFERENCE_PRIORITY:
                if _ref in context and "_quality_map" in context[_ref]:
                    q_map_src = context[_ref]["_quality_map"]
                    break
        if q_map_src is not None:
            q_att = np.asarray(q_map_src, dtype=np.int32).reshape(-1)
            perm = np.random.permutation(q_att.size)
            q_perm = q_att[perm]
            return self._codec.encode(img_array, quality_mcu=q_perm)
        else:
            q_template = attention_map_to_quality_map_waterfilling(H, W, attention_rollout, R_total=1.0)
            q_rand = np.random.randint(1, 101, size=q_template.shape, dtype=np.int32)
            return self._codec.encode(img_array, quality_mcu=q_rand)

    def decode(self, payload):
        return self._codec.decode(payload)

    def count_bits(self, payload):
        return sum(s["bits"] for s in payload["streams"].values())

    def to_bitstream(self, payload):
        return b"".join(payload["streams"][ch]["bytes"] for ch in ["Y", "Cb", "Cr"])

    def from_bitstream(self, payload, received):
        payload_rx = copy.deepcopy(payload)
        offset = 0
        for ch in ["Y", "Cb", "Cr"]:
            n = len(payload["streams"][ch]["bytes"])
            payload_rx["streams"][ch]["bytes"] = received[offset:offset + n]
            offset += n
        return payload_rx


class UniformJPEGMethod(BaseCompressionMethod):
    """Uniform-quality JPEG matched to the bit count of a reference method."""

    name = "uniform_compressed"
    display_name = "Uniform JPEG (equal-bits)"

    @staticmethod
    def _truncate_bitstream_ac_dc(tx_bytes: bytes, payload: dict, target_bytes: int) -> bytes:
        """Truncates the Y+Cb+Cr bitstream in AC -> DC priority order to fit target_bytes."""
        return tx_bytes[:max(1, target_bytes)]

    def __init__(
        self,
        reference_method_name: str | list = AttentionJPEGV1Method.name,
        fixed_quality: int | None = None,
    ):
        if isinstance(reference_method_name, str):
            reference_method_name = [reference_method_name]
        self.reference_method_names = reference_method_name
        self.fixed_quality = fixed_quality
        self._codec = MyJPEG.make_jpeg_codec()

    def encode(self, img_array, attention_rollout, H, W, context=None):
        if self.fixed_quality is not None:
            uniform_quality = self.fixed_quality
        else:
            reference_bits = 0
            if context:
                for _ref_name in self.reference_method_names:
                    _bits = context.get(_ref_name, {}).get("total_bits", 0)
                    if _bits > 0:
                        reference_bits = _bits
                        break
            uniform_quality, _, cached_payload = find_uniform_quality_for_target_bits(img_array, reference_bits)
            payload = cached_payload
            payload["_uniform_quality"] = uniform_quality
            return payload

        payload = self._codec.encode(img_array, quality=uniform_quality)
        payload["_uniform_quality"] = uniform_quality
        return payload

    def decode(self, payload):
        return self._codec.decode(payload)

    def count_bits(self, payload):
        return sum(s["bits"] for s in payload["streams"].values())

    def header_bits(self) -> int:
        """Standard header cost for comparison with AttentionJPEGV4Method."""
        return JPEG_FIXED_HEADER_BITS + SOF0_FIXED_HEADER_BITS + 32

    def to_bitstream(self, payload):
        return b"".join(payload["streams"][ch]["bytes"] for ch in ["Y", "Cb", "Cr"])

    def from_bitstream(self, payload, received):
        payload_rx = copy.deepcopy(payload)
        offset = 0
        for ch in ["Y", "Cb", "Cr"]:
            n = len(payload["streams"][ch]["bytes"])
            payload_rx["streams"][ch]["bytes"] = received[offset:offset + n]
            offset += n
        return payload_rx


def _is_v3_like(method) -> bool:
    """Whether the method produces a V3 codec payload structure (patches, R_patch)."""
    return isinstance(method, AttentionJPEGV3Method) or (
        isinstance(method, AttentionJPEGV2Method) and method.opt
    )


def _truncate_groups_priority(groups: list, target_bytes: int) -> list:
    """Fills UEP groups from tier 0 (most important) first and truncates to at most target_bytes."""
    result = []
    remaining = target_bytes
    for g in groups:
        keep = min(len(g), max(0, remaining))
        result.append(g[:keep])
        remaining -= keep
    return result


def _truncate_v3_q1_floor(method, groups: list, r_total_q1_threshold: float) -> list:
    """If r_total of a V3-type method is below the Q=1 floor threshold (below it the codec cannot compress
    further and outputs the same payload), fills from tier 0 (or from the front if groups has a single
    element) first and truncates the rest (less important)."""
    _r = (getattr(getattr(method, '_codec', None), 'R_total', None)
          or getattr(method, 'R_total', None))
    if not r_total_q1_threshold or _r is None or _r >= r_total_q1_threshold:
        return groups
    ratio = _r / r_total_q1_threshold
    total = sum(len(g) for g in groups)
    return _truncate_groups_priority(groups, max(1, round(ratio * total)))
