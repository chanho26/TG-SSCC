"""Runs the classification experiment of Figs. 3(a), 3(b), and 5 for one setting and one channel seed.

Input: ImageNet image list, rate budget, channel SNR, channel seed, and the schemes to compare.
Output: result JSON with accuracy, channel use, and CRC results (summary and per image).
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from utils.deit_attention_extractor import AttentionExtractor
from utils.attention_utils import process_attention_rollout
from utils.images_utils import load_and_preprocess
from implementation.source_coding.rate_allocation import attention_map_to_quality_map_waterfilling
from utils.dataset_utils import load_image_paths_from_dir, load_labels_from_metadata, _filter_size_outliers
from utils.visualize_attention import (
    show_attention_rollout_overlay,
    show_block_quality_overlay,
    show_v3_patch_quality_overlay,
    show_v3_block_quality_overlay,
)
from implementation.source_coding.methods import (
    AttentionJPEGV1Method, AttentionJPEGV2Method, AttentionJPEGV3Method, AttentionJPEGV4Method,
    RandomJPEGMethod, UniformJPEGMethod,
    _is_v3_like, _truncate_v3_q1_floor,
)
from implementation.source_coding.quality_map_codec import encode_quality_map
from implementation.jscc.ntscc_method import NTSCCMethod, NTSCCIndexMethod, NTSCCIndexAttnMethod
from implementation.channel_coding.polar import polar5g_decode_with_crc
import implementation.source_coding.AttentionJPEGV3 as AttentionJPEGV3
from implementation.source_coding.methods import _truncate_groups_priority
from scripts.patch_fail import v3_patch_fail, uniform_patch_fail, repair as patch_repair


_CW_CHUNK = 512


def _transmit_with_crc(ch, data: bytes):
    """Same transmission as CommSystem.transmit(), but also returns the CRC result of each codeword."""
    if len(data) == 0:
        return data, np.zeros(0, dtype=bool)
    bits_t, n_bits = ch._bytes_to_block_bits(data)
    decs, crcs = [], []
    for s in range(0, bits_t.shape[0], _CW_CHUNK):
        llrs = ch._encode_map_channel_demap(bits_t[s:s + _CW_CHUNK])
        d, c = polar5g_decode_with_crc(llrs, ch.decoder)
        decs.append(d)
        crcs.append(c.detach().cpu().numpy().astype(bool).reshape(-1))
    dec = torch.cat(decs, dim=0)
    crc_np = np.concatenate(crcs)
    return ch._block_bits_to_bytes(dec, n_bits), crc_np


def _crc_summary(crc_pass: np.ndarray) -> dict:
    return {'n_cw': int(crc_pass.size), 'n_fail': int((~crc_pass).sum())}


def _failure_entry(true_label, reason: str) -> dict:
    """Entry of a method that failed to run; counted as a classification failure (wrong top-1/top-5)."""
    return {
        'top1_class': None, 'top1_name': None, 'top1_prob': 0.0, 'top5': [],
        'top1_correct': False if true_label is not None else None,
        'top5_correct': False if true_label is not None else None,
        'failure': reason,
    }


def _enable_qmap_over_channel(method):
    """Makes AttentionJPEGV2Method(opt=True) actually send its quality map over the channel."""
    import types
    if isinstance(method, AttentionJPEGV2Method) and not hasattr(method, 'to_qmap_bytes'):
        if not method.opt:
            raise ValueError('--qmap-over-channel is supported only for v2 --opt (V3 payload)')
        method.to_qmap_bytes = types.MethodType(AttentionJPEGV3Method.to_qmap_bytes, method)
        method._apply_qmap_to_payload = types.MethodType(
            AttentionJPEGV3Method._apply_qmap_to_payload, method)
        method.from_split_bitstream = types.MethodType(
            AttentionJPEGV3Method.from_split_bitstream, method)


class AttentionJPEGV2StdMethod(AttentionJPEGV2Method):
    """Attention JPEG + single-rate polar (UEP disabled)."""
    name = "attentionv2_std"
    display_name = "AttentionJPEG V2 + Polar (single rate)"

    def __init__(self, attn_power=1.0, n_bisect=8, r_lo=0.0002, r_hi=0.1, **kw):
        super().__init__(opt=True, attn_power=attn_power, **kw)
        self.attn_power = attn_power
        self.n_bisect = n_bisect
        self.r_lo = r_lo
        self.r_hi = r_hi


REL_CONTEXT_KEY = '__relevance__'


class RelevanceV2Method(AttentionJPEGV2Method):
    """Fig. 5(a): same V3 codec, UEP, and quality-map path as TG-SSCC; only the relevance is changed."""

    def __init__(self, relevance: str, **kw):
        super().__init__(opt=True, **kw)
        self.relevance = relevance
        self.name = f'rel_{relevance}'
        self.display_name = f'TG-SSCC, relevance={relevance}'

    def encode(self, img_array, attention_rollout, H, W, context=None):
        rel = context[REL_CONTEXT_KEY][self.relevance]
        return super().encode(img_array, rel.astype(np.float32), H, W, context=context)


class ChannelOrderV2Method(AttentionJPEGV2Method):
    """Fig. 5(b): the source (bitstream, quality map) is the same as TG-SSCC; only the UEP tier membership
    changes."""
    _SIGNAL_FREE = ('random', 'reverse')
    _apply_qmap_to_payload = AttentionJPEGV3Method._apply_qmap_to_payload
    from_split_bitstream = AttentionJPEGV3Method.from_split_bitstream

    def __init__(self, order: str, **kw):
        super().__init__(opt=True, **kw)
        self.order = order
        self.name = f'ch_{order}'
        self.display_name = f'TG-SSCC, channel order={order}'

    def encode(self, img_array, attention_rollout, H, W, context=None):
        payload = super().encode(img_array, attention_rollout, H, W, context=context)
        R = np.asarray(payload['R_patch'], dtype=np.float64)
        if self.order == 'reverse':
            order = np.argsort(R, kind='stable')
        elif self.order == 'random':
            order = context[REL_CONTEXT_KEY]['_rng_ch'].permutation(R.size)
        else:
            order = np.argsort(context[REL_CONTEXT_KEY][self.order], kind='stable')[::-1]
        payload['_ch_order'] = np.asarray(order)
        return payload

    def _uep_patch_groups(self, payload, n_tiers: int = 3) -> list:
        order = payload['_ch_order']
        size = len(order) // n_tiers
        groups = [order[i * size:(i + 1) * size].tolist() for i in range(n_tiers)]
        groups[-1].extend(order[n_tiers * size:].tolist())
        return groups

    def to_qmap_bytes(self, payload) -> bytes:
        base = AttentionJPEGV3Method.to_qmap_bytes(self, payload)
        if self.order in self._SIGNAL_FREE:
            return base
        lab = np.zeros(196, dtype=np.uint8)
        for t, g in enumerate(self._uep_patch_groups(payload)):
            lab[g] = t
        packed = (lab[0::4] << 6) | (lab[1::4] << 4) | (lab[2::4] << 2) | lab[3::4]
        return base + packed.astype(np.uint8).tobytes()


def _make_v4_method(args, use_rst_marker: bool) -> AttentionJPEGV4Method:
    """Gives v4 and v4_norst different name/display_name (by RST use), so that selecting both on the CLI does not
    overwrite entries with the same class name."""
    m = AttentionJPEGV4Method(
        R_total=args.r_total, use_attn_interp=args.attn_interp,
        attn_power=args.attn_power, use_rst_marker=use_rst_marker,
    )
    suffix = 'rst_on' if use_rst_marker else 'rst_off'
    m.name = f'attentionv4_{suffix}'
    m.display_name = f"AttentionJPEG V4 (RST {'on' if use_rst_marker else 'off'})"
    return m


class CompressionExperiment:
    """Run DeiT classification experiments across a list of compression methods."""

    def __init__(
        self,
        methods: list,
        model_name: str = 'deit_tiny_patch16_224',
        channel=None,
        channel_std=None,
        modulation: str = '4QAM',
        uniform_match_rate: bool = False,
        r_total_q1_threshold: float = None,
    ):
        self.methods              = methods
        self.channel              = channel
        self.channel_std          = channel_std
        self.qmap_channel         = None
        self.modulation           = modulation
        self._bits_per_sym        = 4 if modulation == '16QAM' else 2
        self.uniform_match_rate   = uniform_match_rate
        self.r_total_q1_threshold = _q1_floor_threshold(r_total_q1_threshold)
        self.patch_repair         = 'none'
        self.repair_unit          = 'patch'
        self.relevance_bank       = None
        self.rel_seed             = 0
        self.extractor            = AttentionExtractor(model_name=model_name)

    def _get_attention_rollout(self, pil_img):
        self.extractor.clear_attention_scores()
        predictions, attention_maps, _ = self.extractor.classify(pil_img, top_k=5)
        rollout = process_attention_rollout(attention_maps)['block_0']
        return rollout, predictions

    def _classify(self, img_array):
        pil_img = Image.fromarray(img_array)
        self.extractor.clear_attention_scores()
        predictions, _, _ = self.extractor.classify(pil_img, top_k=5)
        return predictions

    def _pred_entry(self, preds, true_label):
        return {
            'top1_class': preds[0][0],
            'top1_name': preds[0][1],
            'top1_prob': preds[0][2],
            'top5': [(p[0], p[1], p[2]) for p in preds],
            'top1_correct': (preds[0][0] == true_label) if true_label is not None else None,
            'top5_correct': (true_label in [p[0] for p in preds]) if true_label is not None else None,
        }

    def _run_v4_method(self, method, img_array, attention_rollout, H, W, true_label):
        """Processing for AttentionJPEGV4Method only."""
        import math
        from implementation.awgn_channel.comm_system import UEPChannelSet

        payload = method.encode(img_array, attention_rollout, H, W)
        sof0_raw = method.to_sof0_bytes(payload)
        qmap_raw = method.to_qmap_bytes(payload)
        fixed_header_bits = method.fixed_header_bits()

        patch_decode_fail = np.zeros(196, dtype=bool)
        bps = self._bits_per_sym

        if self.channel is not None:
            ch  = self.channel_std if self.channel_std is not None else self.channel
            qch = self.qmap_channel if self.qmap_channel is not None else ch
            rx_sof0 = qch.transmit(sof0_raw)
            rx_qmap = qch.transmit(qmap_raw)

            if isinstance(self.channel, UEPChannelSet):
                n_tiers = len(self.channel.channels)
                img_groups_raw = method.to_img_bitstream_groups(payload, n_tiers=n_tiers)
                rx_img_groups = [tier_ch.transmit(g) for tier_ch, g in
                                  zip(self.channel.channels, img_groups_raw)]
                recon = method.decode_from_wire_groups(
                    rx_sof0, rx_qmap, rx_img_groups, n_tiers=n_tiers,
                    patch_decode_fail=patch_decode_fail)
                img_ch_bits = sum(
                    math.ceil(len(g) * 8 / tier_ch.K) * tier_ch.N
                    for tier_ch, g in zip(self.channel.channels, img_groups_raw))
                payload_bits = sum(len(g) * 8 for g in img_groups_raw)
            else:
                img_raw = method.to_img_bitstream(payload)
                rx_img  = ch.transmit(img_raw)
                recon = method.decode_from_wire(rx_sof0, rx_qmap, rx_img,
                                                 patch_decode_fail=patch_decode_fail)
                img_ch_bits = math.ceil(len(img_raw) * 8 / ch.K) * ch.N
                payload_bits = len(img_raw) * 8

            sof0_ch_bits  = math.ceil(len(sof0_raw) * 8 / qch.K) * qch.N
            qmap_ch_bits  = math.ceil(len(qmap_raw) * 8 / qch.K) * qch.N
            fixed_ch_bits = math.ceil(fixed_header_bits / ch.K) * ch.N
            header_channel_bits  = sof0_ch_bits + qmap_ch_bits + fixed_ch_bits
            payload_channel_bits = img_ch_bits
            channel_bits = header_channel_bits + payload_channel_bits
            channel_use  = channel_bits // bps
        else:
            recon = method.decode(payload, patch_decode_fail=patch_decode_fail)
            payload_bits = len(method.to_img_bitstream(payload)) * 8
            header_channel_bits = None
            payload_channel_bits = None
            channel_bits = None
            channel_use = None

        preds = self._classify(recon)
        entry = self._pred_entry(preds, true_label)
        header_bits  = len(sof0_raw) * 8 + len(qmap_raw) * 8 + fixed_header_bits
        entry['total_bits']       = header_bits + payload_bits
        entry['header_bits']      = header_bits
        entry['payload_bits']     = payload_bits
        entry['rst_fail_patches'] = int(patch_decode_fail.sum())
        if channel_bits is not None:
            entry['channel_bits']         = channel_bits
            entry['header_channel_bits']  = header_channel_bits
            entry['payload_channel_bits'] = payload_channel_bits
        if channel_use is not None:
            entry['channel_use'] = channel_use
        return entry

    def run_single_image(self, image_path, true_label=None):
        """Run all configured methods on a single image."""
        pil_img = load_and_preprocess(image_path)
        img_array = np.asarray(pil_img, dtype=np.uint8)
        H, W = img_array.shape[:2]

        t_attn = time.perf_counter()
        attention_rollout, pred_orig = self._get_attention_rollout(pil_img)
        t_attn = time.perf_counter() - t_attn

        result = {
            'image_path': image_path,
            'true_label': true_label,
            'original': self._pred_entry(pred_orig, true_label),
            'attention_time_s': t_attn,
        }

        context = {}
        if self.relevance_bank is not None:
            import zlib
            key = zlib.crc32(os.path.relpath(image_path).encode())
            t_rel = time.perf_counter()
            bank = self.relevance_bank.compute(
                pil_img, attention_rollout,
                np.random.default_rng([self.rel_seed, key, 0]))
            bank['_rng_ch'] = np.random.default_rng([self.rel_seed, key, 1])
            result['relevance_time_s'] = time.perf_counter() - t_rel
            result['relevance_info'] = bank['_info']
            context[REL_CONTEXT_KEY] = bank

        if getattr(self, 'ref_cu', None) is not None:
            context['attentionv2_compressed'] = {'channel_use': self.ref_cu[os.path.relpath(image_path)]}

        for method in self.methods:
            t0 = time.perf_counter()
            try:
                entry = self._run_method(method, img_array, attention_rollout, H, W,
                                         true_label, context)
            except (torch.cuda.OutOfMemoryError, MemoryError):
                raise
            except Exception as exc:
                entry = _failure_entry(true_label, f'exception:{type(exc).__name__}: {exc}')
            entry['time_s'] = time.perf_counter() - t0
            context[method.name] = entry
            result[method.name] = entry

        return result

    def _run_method(self, method, img_array, attention_rollout, H, W, true_label, context):
        """Encode -> (channel) -> decode -> classify one method."""
        from implementation.awgn_channel.comm_system import UEPChannelSet
        if isinstance(method, AttentionJPEGV2StdMethod):
            return self._run_v2_std(method, img_array, attention_rollout, H, W, true_label, context)

        if isinstance(method, AttentionJPEGV4Method):
            return self._run_v4_method(method, img_array, attention_rollout, H, W, true_label)

        payload = method.encode(img_array, attention_rollout, H, W, context=context)

        channel_bits = None
        channel_use  = None
        fail_mask    = None
        crc_log      = {}
        qmap_raw     = None
        ntscc_actual_cu = None
        bps = self._bits_per_sym
        if isinstance(method, NTSCCMethod):
            channel_bits = method.count_bits(payload, bits_per_symbol=bps)
            channel_use  = payload["channel_uses"]
            ntscc_actual_cu = payload.get('actual_channel_uses')
        elif self.channel is not None:
            use_qmap_ch = (self.qmap_channel is not None
                           and hasattr(method, 'to_qmap_bytes'))
            if isinstance(self.channel, UEPChannelSet) and _is_v3_like(method):
                if use_qmap_ch:
                    qmap_raw = method.to_qmap_bytes(payload)
                    rx_qmap, qmap_crc = _transmit_with_crc(self.qmap_channel, qmap_raw)
                    qmap_ch_bits = math.ceil(len(qmap_raw) * 8 /
                                              self.qmap_channel.K) * self.qmap_channel.N
                    crc_log['qmap'] = _crc_summary(qmap_crc)
                else:
                    rx_qmap = None; qmap_ch_bits = 0
                groups    = method.to_bitstream_groups(payload)
                groups    = _truncate_v3_q1_floor(method, groups, self.r_total_q1_threshold)
                rx_groups, tier_logs, tier_crcs = [], [], []
                for g, tch in zip(groups, self.channel.channels):
                    rx_g, crc_g = _transmit_with_crc(tch, g)
                    rx_groups.append(rx_g)
                    tier_crcs.append(crc_g)
                    tier_logs.append({'src_bits': len(g) * 8, **_crc_summary(crc_g)})
                crc_log['tiers'] = tier_logs
                fail_mask = v3_patch_fail(
                    payload, method._uep_patch_groups(payload, len(groups)),
                    [len(g) for g in groups], tier_crcs, [c.K for c in self.channel.channels])
                img_ch_bits = sum(math.ceil(len(g) * 8 / ch.K) * ch.N
                                  for g, ch in zip(groups, self.channel.channels))
                payload = method.from_bitstream_groups(payload, rx_groups)
                if rx_qmap is not None:
                    method._apply_qmap_to_payload(payload, rx_qmap)
                channel_bits = qmap_ch_bits + img_ch_bits
                channel_use  = channel_bits // bps
            else:
                ch = self.channel_std if self.channel_std is not None else self.channel
                if use_qmap_ch:
                    qmap_raw = method.to_qmap_bytes(payload)
                    img_raw  = method.to_img_bitstream(payload)
                    if _is_v3_like(method):
                        img_raw = _truncate_v3_q1_floor(
                            method, [img_raw], self.r_total_q1_threshold)[0]
                    rx_qmap, qmap_crc = _transmit_with_crc(self.qmap_channel, qmap_raw)
                    rx_img,  img_crc  = _transmit_with_crc(ch, img_raw)
                    crc_log['qmap'] = _crc_summary(qmap_crc)
                    crc_log['payload'] = {'src_bits': len(img_raw) * 8, **_crc_summary(img_crc)}
                    payload  = method.from_split_bitstream(payload, rx_qmap, rx_img)
                    qmap_ch_bits = math.ceil(len(qmap_raw) * 8 /
                                              self.qmap_channel.K) * self.qmap_channel.N
                    img_ch_bits  = math.ceil(len(img_raw) * 8 / ch.K) * ch.N
                    channel_bits = qmap_ch_bits + img_ch_bits
                else:
                    if _is_v3_like(method):
                        qmap_part = method.to_qmap_bytes(payload)
                        img_part  = method.to_img_bitstream(payload)
                        img_part  = _truncate_v3_q1_floor(
                            method, [img_part], self.r_total_q1_threshold)[0]
                        tx_bytes  = qmap_part + img_part
                    else:
                        tx_bytes = method.to_bitstream(payload)
                    if isinstance(method, UniformJPEGMethod) and hasattr(method, 'reference_method_names'):
                        for _ref in method.reference_method_names:
                            _tgt_cu = context.get(_ref, {}).get('channel_use', 0)
                            if _tgt_cu > 0:
                                _tgt_bytes = max(1, _tgt_cu * bps * ch.K // (ch.N * 8))
                                if len(tx_bytes) > _tgt_bytes:
                                    tx_bytes = UniformJPEGMethod._truncate_bitstream_ac_dc(
                                        tx_bytes, payload, _tgt_bytes)
                                break
                    rx_bytes, pl_crc = _transmit_with_crc(ch, tx_bytes)
                    crc_log['payload'] = {'src_bits': len(tx_bytes) * 8, **_crc_summary(pl_crc)}
                    if 'streams' in payload:
                        _orig = sum(len(payload['streams'][c]['bytes'])
                                    for c in ['Y', 'Cb', 'Cr'] if c in payload.get('streams', {}))
                        if len(rx_bytes) < _orig:
                            rx_bytes = rx_bytes + bytes(_orig - len(rx_bytes))
                    if isinstance(method, UniformJPEGMethod):
                        fail_mask = uniform_patch_fail(payload, pl_crc, ch.K, len(tx_bytes), rx_bytes)
                    payload  = method.from_bitstream(payload, rx_bytes)
                    channel_bits = math.ceil(len(tx_bytes) * 8 / ch.K) * ch.N
                channel_use = channel_bits // bps

        _no_ch_bits = None
        if self.channel is None:
            if _is_v3_like(method):
                _groups = method.to_bitstream_groups(payload)
                _groups_trunc = _truncate_v3_q1_floor(
                    method, _groups, self.r_total_q1_threshold)
                _no_ch_bits = sum(len(g) * 8 for g in _groups_trunc)
                payload = method.from_bitstream_groups(payload, _groups_trunc)
            elif (self.uniform_match_rate and isinstance(method, UniformJPEGMethod)
                  and hasattr(method, 'reference_method_names')):
                for _ref in method.reference_method_names:
                    _ref_bits = context.get(_ref, {}).get('total_bits', 0)
                    if _ref_bits > 0:
                        _tx = method.to_bitstream(payload)
                        if len(_tx) * 8 > _ref_bits:
                            _tgt = max(1, _ref_bits // 8)
                            _tx  = UniformJPEGMethod._truncate_bitstream_ac_dc(
                                       _tx, payload, _tgt)
                            if 'streams' in payload:
                                _orig = sum(len(payload['streams'][c]['bytes'])
                                    for c in ['Y','Cb','Cr']
                                    if c in payload.get('streams', {}))
                                _rx = _tx + bytes(max(0, _orig - len(_tx)))
                            else:
                                _rx = _tx
                            payload = method.from_bitstream(payload, _rx)
                            _no_ch_bits = len(_tx) * 8
                        break

        qmap_src_bits = None
        if 'keep_block_q' in payload:
            qmap_src_bits = (2 + len(encode_quality_map(payload))) * 8
        if qmap_raw is not None:
            qmap_src_bits = len(qmap_raw) * 8

        recon = method.decode(payload)
        bits = _no_ch_bits if _no_ch_bits is not None else method.count_bits(payload)
        preds = self._classify(recon)

        entry = self._pred_entry(preds, true_label)
        self._apply_repair(entry, recon, fail_mask, true_label)
        if isinstance(method, NTSCCMethod) and payload.get('n_idx_err') is not None:
            entry['n_idx_err'] = payload['n_idx_err']
            if payload.get('recon_ideal') is not None:
                ip = self._pred_entry(self._classify(payload['recon_ideal']), true_label)
                entry['ideal_side_info'] = {k: ip[k] for k in ('top1_class', 'top1_correct', 'top5_correct')}
        entry['total_bits'] = bits
        if qmap_src_bits is not None:
            entry['qmap_bits'] = qmap_src_bits
        if crc_log:
            entry['crc'] = crc_log
        if ntscc_actual_cu is not None:
            entry['ntscc_actual_channel_use'] = ntscc_actual_cu
            if payload.get('eta') is not None:
                entry['ntscc_eta'] = float(payload['eta'])
        if 'qmap' in crc_log and crc_log['qmap']['n_fail'] > 0:
            self._apply_map_fail(entry, true_label)
        if channel_bits is not None:
            entry['channel_bits'] = channel_bits
            if (isinstance(self.channel, UEPChannelSet)
                    and _is_v3_like(method)
                    and self.channel_std is not None):
                code_rate_std = self.channel_std.K / self.channel_std.N
                entry['total_bits'] = int(channel_bits * code_rate_std)
        if channel_use is not None:
            entry['channel_use'] = channel_use
        if isinstance(method, UniformJPEGMethod):
            entry['uniform_quality'] = payload.get('_uniform_quality')

        if '_quality_map' in payload:
            entry['_quality_map'] = payload['_quality_map']

        return entry

    def _apply_repair(self, entry, recon, fail_mask, true_label):
        """Bilinear repair of patches whose CRC failed."""
        if fail_mask is None:
            return
        entry['n_fail_patches'] = int(np.sum(fail_mask.any(axis=0)))
        entry['n_fail_patches_yc'] = [int(x) for x in fail_mask.sum(axis=1)]
        mode = self.patch_repair
        if mode == 'none':
            return
        if entry['n_fail_patches'] == 0:
            alt = {k: entry[k] for k in ('top1_class', 'top1_correct', 'top5_correct')}
        else:
            rep_entry = self._pred_entry(self._classify(patch_repair(recon, fail_mask, self.repair_unit)),
                                         true_label)
            alt = {k: rep_entry[k] for k in ('top1_class', 'top1_correct', 'top5_correct')}
            if mode == 'bilinear':
                base = {k: entry[k] for k in ('top1_class', 'top1_correct', 'top5_correct')}
                entry.update({k: rep_entry[k] for k in ('top1_class', 'top1_name', 'top1_prob', 'top5',
                                                        'top1_correct', 'top5_correct')})
                alt = base
        entry['repair' if mode == 'both' else 'no_repair'] = alt

    @staticmethod
    def _apply_map_fail(entry, true_label):
        """Quality-map CRC failure -> classification failure (main, repaired, and no-repair results)."""
        entry['ignored_map_failure_top1_correct'] = entry['top1_correct']
        entry['ignored_map_failure_top5_correct'] = entry['top5_correct']
        if true_label is not None:
            entry['top1_correct'] = False
            entry['top5_correct'] = False
            for k in ('repair', 'no_repair'):
                if k in entry:
                    entry[k]['top1_correct'] = False
                    entry[k]['top5_correct'] = False
        entry['failure'] = 'qmap_crc_fail'

    def _run_v2_std(self, method, img_array, attention_rollout, H, W, true_label, context):
        """Attention JPEG + single-rate polar."""
        ref = context.get(AttentionJPEGV2Method.name, {})
        target_cu = ref.get('channel_use')
        if target_cu is None and self.v2std_match_cu:
            raise RuntimeError('v2_std needs the v2 (UEP) channel_use of the same image '
                               '(put v2 before v2_std in --methods)')
        ch  = self.v2std_channel
        bps = self._bits_per_sym
        send_map = hasattr(method, 'to_qmap_bytes')
        thr = self.r_total_q1_threshold

        def build(r):
            codec   = AttentionJPEGV3.make_jpeg_codec(R_total=r, attn_power=method.attn_power)
            payload = codec.encode(img_array, attn_14x14=attention_rollout,
                                   use_interp=method.use_attn_interp)
            img_raw = method.to_bitstream_groups(payload, n_tiers=1)[0]
            if thr and r < thr:
                img_raw = _truncate_groups_priority([img_raw], max(1, round(r / thr * len(img_raw))))[0]
            qmap_raw = method.to_qmap_bytes(payload) if send_map else b''
            qch = self.v2std_qmap_channel or ch
            cu = (math.ceil(len(qmap_raw) * 8 / qch.K) * qch.N
                  + math.ceil(len(img_raw) * 8 / ch.K) * ch.N) // bps
            return payload, img_raw, qmap_raw, cu

        if not self.v2std_match_cu:
            r_found = self.v2std_r_total
            payload, img_raw, qmap_raw, cu = build(r_found)
            best = (r_found, (payload, img_raw, qmap_raw, cu))
            lo = hi = None
        else:
            lo, hi = method.r_lo, method.r_hi
            best = None
        for _ in (range(method.n_bisect) if self.v2std_match_cu else ()):
            mid = (lo + hi) / 2
            cand = build(mid)
            if best is None or abs(cand[3] - target_cu) < abs(best[1][3] - target_cu):
                best = (mid, cand)
            if cand[3] < target_cu:
                lo = mid
            else:
                hi = mid
        r_found, (payload, img_raw, qmap_raw, cu) = best

        crc_log = {}
        rx_img, img_crc = _transmit_with_crc(ch, img_raw)
        crc_log['payload'] = {'src_bits': len(img_raw) * 8, **_crc_summary(img_crc)}
        payload_rx = method.from_bitstream_groups(payload, [rx_img])
        if send_map:
            qch = self.v2std_qmap_channel or ch
            rx_qmap, qmap_crc = _transmit_with_crc(qch, qmap_raw)
            crc_log['qmap'] = _crc_summary(qmap_crc)
            method._apply_qmap_to_payload(payload_rx, rx_qmap)

        recon = method.decode(payload_rx)
        preds = self._classify(recon)
        entry = self._pred_entry(preds, true_label)
        self._apply_repair(entry, recon, v3_patch_fail(
            payload, method._uep_patch_groups(payload, 1), [len(img_raw)], [img_crc], [ch.K]),
            true_label)
        channel_bits = cu * bps
        entry.update({
            'r_total_found': r_found,
            'total_bits':    len(img_raw) * 8 + len(qmap_raw) * 8,
            'qmap_bits':     len(qmap_raw) * 8 if send_map else (2 + len(encode_quality_map(payload))) * 8,
            'channel_bits':  channel_bits,
            'channel_use':   cu,
            'target_channel_use': target_cu,
            'cu_rel_diff':   (abs(cu - target_cu) / max(target_cu, 1)) if target_cu else None,
            'crc':           crc_log,
        })
        if 'qmap' in crc_log and crc_log['qmap']['n_fail'] > 0:
            self._apply_map_fail(entry, true_label)
        return entry

    def visualize_single_image(self, image_path, save_dir=None):
        """Visualizes attention rollout + V1/V3 quality maps and saves them as separate files."""
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            print(f"\n[visualize_single_image] saving maps to: {save_dir}")

        pil_img = load_and_preprocess(image_path)
        img_array = np.asarray(pil_img, dtype=np.uint8)
        H, W = img_array.shape[:2]

        attention_rollout, _ = self._get_attention_rollout(pil_img)

        save_attn = os.path.join(save_dir, "attention_rollout.png") if save_dir else None
        show_attention_rollout_overlay(
            pil_img, attention_rollout,
            show_grid=True, show_values=False, save_path=save_attn, dpi=250,
        )

        for method in self.methods:
            if isinstance(method, AttentionJPEGV1Method):
                quality_map = attention_map_to_quality_map_waterfilling(
                    H, W, attention_rollout, R_total=method.R_total
                )
                save_qmap = os.path.join(save_dir, "quality_map_v1.png") if save_dir else None
                show_block_quality_overlay(
                    pil_img, quality_map,
                    alpha=0.65, show_colorbar=True, show_grid=False, save_path=save_qmap,
                )

            if _is_v3_like(method):
                payload = method.encode(img_array, attention_rollout, H, W)
                keep_mask    = np.asarray(payload["attn_v2"]["keep_mask_196"], dtype=bool)
                patch_q      = np.asarray(payload["attn_v2"]["patch_q_196_u8"], dtype=np.uint8)
                keep_block_q = payload.get("keep_block_q", {})

                save_v3p = os.path.join(save_dir, "quality_map_v3_patches.png") if save_dir else None
                show_v3_patch_quality_overlay(
                    pil_img, keep_mask, patch_q,
                    show_values=True, save_path=save_v3p, dpi=250,
                )

                save_v3b = os.path.join(save_dir, "quality_map_v3_blocks.png") if save_dir else None
                show_v3_block_quality_overlay(
                    pil_img, keep_mask, keep_block_q, patch_q, H, W,
                    save_path=save_v3b, dpi=250,
                )

    def visualize_reconstructions(self, image_path, save_path=None):
        """Encode and decode one image with each method, display side-by-side."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pil_img = load_and_preprocess(image_path)
        img_array = np.asarray(pil_img, dtype=np.uint8)
        H, W = img_array.shape[:2]

        attention_rollout, pred_orig = self._get_attention_rollout(pil_img)
        orig_label = f"{pred_orig[0][1]}\n({pred_orig[0][2]:.2f})"

        recons = []
        context = {}

        import math
        from implementation.awgn_channel.comm_system import UEPChannelSet

        for method in self.methods:
            payload = method.encode(img_array, attention_rollout, H, W, context=context)

            channel_bits = None
            channel_use  = None
            bps = self._bits_per_sym
            if isinstance(method, NTSCCMethod):
                channel_bits = method.count_bits(payload, bits_per_symbol=bps)
                channel_use  = payload["channel_uses"]
            elif self.channel is not None:
                use_qmap_ch = (self.qmap_channel is not None
                               and hasattr(method, 'to_qmap_bytes'))
                if isinstance(self.channel, UEPChannelSet) and _is_v3_like(method):
                    if use_qmap_ch:
                        qmap_raw = method.to_qmap_bytes(payload)
                        rx_qmap  = self.qmap_channel.transmit(qmap_raw)
                        qmap_ch_bits = math.ceil(len(qmap_raw) * 8 /
                                                  self.qmap_channel.K) * self.qmap_channel.N
                    else:
                        rx_qmap = None
                        qmap_ch_bits = 0
                    groups    = method.to_bitstream_groups(payload)
                    groups    = _truncate_v3_q1_floor(method, groups, self.r_total_q1_threshold)
                    rx_groups = self.channel.transmit_groups(groups)
                    payload   = method.from_bitstream_groups(payload, rx_groups)
                    if rx_qmap is not None:
                        method._apply_qmap_to_payload(payload, rx_qmap)
                    channel_bits = qmap_ch_bits + sum(
                        math.ceil(len(g) * 8 / ch.K) * ch.N
                        for g, ch in zip(groups, self.channel.channels)
                    )
                    channel_use = channel_bits // bps
                else:
                    ch = self.channel_std if self.channel_std is not None else self.channel
                    if use_qmap_ch:
                        qmap_raw = method.to_qmap_bytes(payload)
                        img_raw  = method.to_img_bitstream(payload)
                        if _is_v3_like(method):
                            img_raw = _truncate_v3_q1_floor(
                                method, [img_raw], self.r_total_q1_threshold)[0]
                        rx_qmap  = self.qmap_channel.transmit(qmap_raw)
                        rx_img   = ch.transmit(img_raw)
                        payload  = method.from_split_bitstream(payload, rx_qmap, rx_img)
                        channel_bits = (math.ceil(len(qmap_raw)*8/self.qmap_channel.K)
                                        * self.qmap_channel.N
                                        + math.ceil(len(img_raw)*8/ch.K) * ch.N)
                    else:
                        if _is_v3_like(method):
                            qmap_part = method.to_qmap_bytes(payload)
                            img_part  = method.to_img_bitstream(payload)
                            img_part  = _truncate_v3_q1_floor(
                                method, [img_part], self.r_total_q1_threshold)[0]
                            tx_bytes  = qmap_part + img_part
                        else:
                            tx_bytes = method.to_bitstream(payload)
                        if isinstance(method, UniformJPEGMethod) and hasattr(method, 'reference_method_names'):
                            for _ref in method.reference_method_names:
                                _tgt_cu = context.get(_ref, {}).get('channel_use', 0)
                                if _tgt_cu > 0:
                                    _tgt_bytes = max(1, _tgt_cu * bps * ch.K // (ch.N * 8))
                                    if len(tx_bytes) > _tgt_bytes:
                                        tx_bytes = UniformJPEGMethod._truncate_bitstream_ac_dc(
                                            tx_bytes, payload, _tgt_bytes)
                                    break
                        rx_bytes = ch.transmit(tx_bytes)
                        if 'streams' in payload:
                            _orig = sum(len(payload['streams'][c]['bytes'])
                                        for c in ['Y', 'Cb', 'Cr'] if c in payload.get('streams', {}))
                            if len(rx_bytes) < _orig:
                                rx_bytes = rx_bytes + bytes(_orig - len(rx_bytes))
                        payload  = method.from_bitstream(payload, rx_bytes)
                        channel_bits = math.ceil(len(tx_bytes) * 8 / ch.K) * ch.N
                    channel_use = channel_bits // bps

            _no_ch_bits = None
            if self.channel is None:
                if _is_v3_like(method):
                    _groups = method.to_bitstream_groups(payload)
                    _groups_trunc = _truncate_v3_q1_floor(
                        method, _groups, self.r_total_q1_threshold)
                    _no_ch_bits = sum(len(g) * 8 for g in _groups_trunc)
                    payload = method.from_bitstream_groups(payload, _groups_trunc)
                elif (self.uniform_match_rate and isinstance(method, UniformJPEGMethod)
                      and hasattr(method, 'reference_method_names')):
                    for _ref in method.reference_method_names:
                        _ref_bits = context.get(_ref, {}).get('total_bits', 0)
                        if _ref_bits > 0:
                            _tx = method.to_bitstream(payload)
                            if len(_tx) * 8 > _ref_bits:
                                _tgt = max(1, _ref_bits // 8)
                                _tx  = UniformJPEGMethod._truncate_bitstream_ac_dc(
                                           _tx, payload, _tgt)
                                if 'streams' in payload:
                                    _orig = sum(len(payload['streams'][c]['bytes'])
                                        for c in ['Y','Cb','Cr']
                                        if c in payload.get('streams', {}))
                                    _rx = _tx + bytes(max(0, _orig - len(_tx)))
                                else:
                                    _rx = _tx
                                payload = method.from_bitstream(payload, _rx)
                                _no_ch_bits = len(_tx) * 8
                            break

            recon = method.decode(payload)
            preds = self._classify(recon)

            mse = np.mean((img_array.astype(np.float64) - recon.astype(np.float64)) ** 2)
            psnr = 10 * np.log10(255.0 ** 2 / mse) if mse > 0 else float('inf')
            top1_label = f"{preds[0][1]}\n({preds[0][2]:.2f})"

            bits = _no_ch_bits if _no_ch_bits is not None else method.count_bits(payload)
            recons.append((method.display_name, recon, psnr, top1_label, bits, channel_bits))

            entry = self._pred_entry(preds, None)
            entry['total_bits'] = bits
            if channel_bits is not None:
                entry['channel_bits'] = channel_bits
                if (isinstance(self.channel, UEPChannelSet)
                        and _is_v3_like(method)
                        and self.channel_std is not None):
                    code_rate_std = self.channel_std.K / self.channel_std.N
                    entry['total_bits'] = int(channel_bits * code_rate_std)
            if channel_use is not None:
                entry['channel_use'] = channel_use
            if 'keep_block_q' in payload:
                entry['qmap_bits'] = (2 + len(encode_quality_map(payload))) * 8
            if isinstance(method, UniformJPEGMethod):
                entry['uniform_quality'] = payload.get('_uniform_quality')
            if '_quality_map' in payload:
                entry['_quality_map'] = payload['_quality_map']
            context[method.name] = entry

        n_cols = 1 + len(recons)
        fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
        if n_cols == 1:
            axes = [axes]

        axes[0].imshow(img_array)
        axes[0].set_title(f"Original\n{orig_label}", fontsize=9)
        axes[0].axis('off')

        for ax, (name, recon, psnr, label, bits, channel_bits) in zip(axes[1:], recons):
            ax.imshow(recon)
            psnr_str = f"{psnr:.1f} dB" if psnr != float('inf') else "∞ dB"
            if channel_bits is not None:
                ch_kb  = channel_bits / (8 * 1024)
                src_kb = bits / (8 * 1024)
                size_str = f"{ch_kb:.1f} KB (src:{src_kb:.1f})"
            else:
                size_str = f"{bits / (8 * 1024):.1f} KB"
            ax.set_title(f"{name}\nPSNR:{psnr_str} | {size_str}\n{label}", fontsize=8)
            ax.axis('off')

        plt.tight_layout()
        if save_path is None:
            import tempfile
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            save_path = tmp.name
            tmp.close()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            os.system(f"open {save_path}")
        else:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved visualization to: {save_path}")

    def run_batch(self, image_paths, true_labels=None, checkpoint_fn=None, checkpoint_every=100):
        """Run all methods over a list of images."""
        for _m in self.methods:
            if isinstance(_m, NTSCCMethod):
                print("Pre-loading NTSCC model...", flush=True)
                _m._ensure_model()
                print("NTSCC model ready.", flush=True)
                break

        results = []
        for i, img_path in enumerate(tqdm(image_paths, desc="Processing images")):
            true_label = true_labels[i] if true_labels is not None else None
            try:
                results.append(self.run_single_image(img_path, true_label=true_label))
            except (torch.cuda.OutOfMemoryError, MemoryError):
                raise
            except Exception as e:
                import traceback
                print(f"\nError processing {img_path}: {e}")
                traceback.print_exc()
                reason = f'image_exception:{type(e).__name__}: {e}'
                res = {'image_path': img_path, 'true_label': true_label,
                       'original': _failure_entry(true_label, reason)}
                for m in self.methods:
                    res[m.name] = _failure_entry(true_label, reason)
                results.append(res)
            if checkpoint_fn is not None and (i + 1) % checkpoint_every == 0:
                checkpoint_fn(results)
        return results

    def compute_metrics(self, results):
        """Aggregate top-1/top-5 accuracy and avg bits across results."""
        method_names = ['original'] + [m.name for m in self.methods]

        metrics = {'num_images': len(results)}
        for name in method_names:
            metrics[name] = {
                'top1_correct': 0, 'top5_correct': 0,
                'top1_accuracy': 0.0, 'top5_accuracy': 0.0,
                'avg_confidence': 0.0,
                'total_bits': 0.0 if name != 'original' else None,
                'total_channel_bits': 0.0 if name != 'original' else None,
                'total_qmap_bits': 0.0 if name != 'original' else None,
                'total_channel_use': 0.0 if name != 'original' else None,
            }

        cnt = {name: {'total_bits': 0, 'total_channel_bits': 0,
                      'total_qmap_bits': 0, 'total_channel_use': 0} for name in method_names}
        for res in results:
            for name in method_names:
                if name not in res:
                    continue
                entry = res[name]
                if entry.get('top1_correct'):
                    metrics[name]['top1_correct'] += 1
                if entry.get('top5_correct'):
                    metrics[name]['top5_correct'] += 1
                metrics[name]['avg_confidence'] += entry.get('top1_prob', 0.0)
                if entry.get('failure'):
                    reason = entry['failure'].split(':')[0]
                    fc = metrics[name].setdefault('failures', {})
                    fc[reason] = fc.get(reason, 0) + 1
                if name != 'original':
                    for src, dst in (('total_bits', 'total_bits'), ('channel_bits', 'total_channel_bits'),
                                     ('qmap_bits', 'total_qmap_bits'), ('channel_use', 'total_channel_use')):
                        if entry.get(src) is not None:
                            metrics[name][dst] += entry[src]
                            cnt[name][dst] += 1

        n = len(results)
        if n > 0:
            for name in method_names:
                metrics[name]['top1_accuracy'] = metrics[name]['top1_correct'] / n * 100
                metrics[name]['top5_accuracy'] = metrics[name]['top5_correct'] / n * 100
                metrics[name]['avg_confidence'] /= n
                if name != 'original':
                    c = cnt[name]
                    if c['total_bits']:
                        metrics[name]['total_bits'] /= c['total_bits']
                        metrics[name]['avg_bits_kb'] = metrics[name]['total_bits'] / (8 * 1024)
                    if c['total_channel_bits']:
                        metrics[name]['total_channel_bits'] /= c['total_channel_bits']
                        metrics[name]['avg_channel_bits_kb'] = metrics[name]['total_channel_bits'] / (8 * 1024)
                    if c['total_qmap_bits']:
                        metrics[name]['total_qmap_bits'] /= c['total_qmap_bits']
                        metrics[name]['avg_qmap_kb'] = metrics[name]['total_qmap_bits'] / (8 * 1024)
                    if c['total_channel_use']:
                        metrics[name]['total_channel_use'] /= c['total_channel_use']
                        metrics[name]['avg_channel_use'] = metrics[name]['total_channel_use']

        return metrics

    def print_metrics(self, metrics):
        """Print formatted experiment results."""
        col_w = max(32, max((len(m.display_name) for m in self.methods), default=0) + 2)

        has_channel     = any(metrics.get(m.name, {}).get('avg_channel_bits_kb') is not None
                              for m in self.methods)
        has_qmap        = any(metrics.get(m.name, {}).get('avg_qmap_kb') is not None
                              for m in self.methods)
        has_channel_use = any(metrics.get(m.name, {}).get('avg_channel_use') is not None
                              for m in self.methods)

        if has_channel_use:
            header = (f"{'Method':<{col_w}} {'Top-1':>8} {'Top-5':>8} {'Conf':>8}"
                      f" {'Src_KB':>8} {'CH_Use':>9}")
        elif has_channel:
            header = f"{'Method':<{col_w}} {'Top-1':>8} {'Top-5':>8} {'Conf':>8} {'Src_KB':>8} {'CH_KB':>8}"
        elif has_qmap:
            header = f"{'Method':<{col_w}} {'Top-1':>8} {'Top-5':>8} {'Conf':>8} {'Total_KB':>9} {'QMap_KB':>8}"
        else:
            header = f"{'Method':<{col_w}} {'Top-1':>8} {'Top-5':>8} {'Conf':>8} {'KB':>8}"
        sep = "=" * len(header)

        print(f"\n{sep}\nCOMPRESSION EXPERIMENT RESULTS\n{sep}")
        print(f"Images: {metrics['num_images']}")
        if has_channel_use:
            print("  Src_KB = source bits  |  CH_Use = avg channel uses (complex symbols, basis of comparison)")
        elif has_channel:
            print("  Src_KB = source coding only  |  CH_KB = source + channel coding (actual transmitted size)")
        if has_qmap and not has_channel_use:
            print("  Total_KB = img + quality map  |  QMap_KB = compressed quality map (incl. 2-byte header)")
        print(f"\n{'-'*len(header)}\n{header}\n{'-'*len(header)}")

        display_order = [('original', 'Original (no compression)')] + \
                        [(m.name, m.display_name) for m in self.methods]

        for key, label in display_order:
            if key not in metrics:
                continue
            m = metrics[key]
            bits_kb = m.get('avg_bits_kb', '-')
            bits_str = f"{bits_kb:.2f}" if isinstance(bits_kb, float) else "-"
            if has_channel_use:
                cuse = m.get('avg_channel_use')
                cuse_str = f"{int(cuse):>9,}" if cuse is not None else f"{'—':>9}"
                print(f"{label:<{col_w}} {m['top1_accuracy']:>7.2f}% {m['top5_accuracy']:>7.2f}% "
                      f"{m['avg_confidence']:>8.4f} {bits_str:>8} {cuse_str}")
            elif has_channel:
                ch_kb = m.get('avg_channel_bits_kb')
                ch_str = f"{ch_kb:.2f}" if ch_kb is not None else "-"
                print(f"{label:<{col_w}} {m['top1_accuracy']:>7.2f}% {m['top5_accuracy']:>7.2f}% "
                      f"{m['avg_confidence']:>8.4f} {bits_str:>8} {ch_str:>8}")
            elif has_qmap:
                qmap_kb = m.get('avg_qmap_kb')
                qmap_str = f"{qmap_kb:.2f}" if qmap_kb is not None else "-"
                print(f"{label:<{col_w}} {m['top1_accuracy']:>7.2f}% {m['top5_accuracy']:>7.2f}% "
                      f"{m['avg_confidence']:>8.4f} {bits_str:>9} {qmap_str:>8}")
            else:
                print(f"{label:<{col_w}} {m['top1_accuracy']:>7.2f}% {m['top5_accuracy']:>7.2f}% "
                      f"{m['avg_confidence']:>8.4f} {bits_str:>8}")

        print(sep)
        print(f"\nDELTA vs Original:\n{'-'*len(header)}")
        orig = metrics.get('original', {})
        for key, label in display_order[1:]:
            if key not in metrics:
                continue
            m = metrics[key]
            d1 = m['top1_accuracy'] - orig.get('top1_accuracy', 0)
            d5 = m['top5_accuracy'] - orig.get('top5_accuracy', 0)
            dc = m['avg_confidence'] - orig.get('avg_confidence', 0)
            print(f"{label:<{col_w}} {d1:>+7.2f}% {d5:>+7.2f}% {dc:>+8.4f}")
        print(sep)

    _PER_IMAGE_KEYS = (
        'top1_class', 'top1_prob', 'top1_correct', 'top5_correct',
        'total_bits', 'qmap_bits', 'channel_bits', 'channel_use', 'uniform_quality',
        'crc', 'failure', 'ignored_map_failure_top1_correct',
        'ignored_map_failure_top5_correct', 'time_s',
        'r_total_found', 'target_channel_use', 'cu_rel_diff', 'ntscc_actual_channel_use', 'ntscc_eta',
        'n_fail_patches', 'n_fail_patches_yc', 'repair', 'no_repair',
        'n_idx_err', 'ideal_side_info',
    )

    def _per_image_records(self, results, method_names):
        """Per-image record for paired tests, CIs, and CRC statistics (top-5 as class ids only)."""
        records = []
        for res in results:
            path = res.get('image_path')
            rec = {
                'image': os.path.relpath(path) if path else None,
                'true_label': res.get('true_label'),
                'attention_time_s': res.get('attention_time_s'),
                'relevance_time_s': res.get('relevance_time_s'),
                'relevance_info': res.get('relevance_info'),
            }
            for name in method_names:
                e = res.get(name)
                if e is None:
                    continue
                r = {k: e[k] for k in self._PER_IMAGE_KEYS if k in e}
                r['top5_classes'] = [t[0] for t in e.get('top5', [])]
                rec[name] = r
            records.append(rec)
        return records

    def save_results(self, results, metrics, output_path, args_dict=None):
        """Save experiment config + metrics + per-class summary to JSON."""
        def _to_json(obj):
            if isinstance(obj, dict):
                return {k: _to_json(v) for k, v in obj.items() if not k.startswith('_')}
            if isinstance(obj, list):
                return [_to_json(v) for v in obj]
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return obj

        method_names = ['original'] + [m.name for m in self.methods]
        class_groups = {}
        for res in results:
            key = str(res.get('true_label')) if res.get('true_label') is not None else 'unknown'
            if key not in class_groups:
                class_groups[key] = []
            class_groups[key].append(res)

        per_class_summary = {}
        for cls_key, cls_results in class_groups.items():
            n = len(cls_results)
            entry = {'num_images': n}
            for name in method_names:
                top1 = sum(1 for r in cls_results if r.get(name, {}).get('top1_correct'))
                top5 = sum(1 for r in cls_results if r.get(name, {}).get('top5_correct'))
                entry[name] = {
                    'top1_correct': top1,
                    'top5_correct': top5,
                    'top1_acc': round(top1 / n * 100, 2) if n > 0 else 0.0,
                    'top5_acc': round(top5 / n * 100, 2) if n > 0 else 0.0,
                }
            per_class_summary[cls_key] = entry

        per_image = self._per_image_records(results, method_names)
        from scripts.derived_metrics import add_derived_metrics
        metrics = add_derived_metrics(_to_json(metrics), _to_json(per_image))
        output_data = _to_json({
            'experiment_config': {
                'model': 'deit_tiny_patch16_224',
                'args': args_dict,
                'methods': [
                    {'name': m.name, 'display_name': m.display_name,
                     'params': {k: v for k, v in vars(m).items()
                                if not k.startswith('_') and not callable(v)},
                     'qmap_over_channel': hasattr(m, 'to_qmap_bytes')}
                    for m in self.methods
                ],
            },
            'metrics': metrics,
            'per_class_summary': per_class_summary,
            'per_image': per_image,
        })
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {output_path}")


def _split_by_match_quality(results, ref_name, target_name, tol=0.10):
    """Splits images into matched/unmatched by the channel_use (or total_bits) difference of target_name vs
    ref_name."""
    matched, unmatched = [], []
    for r in results:
        ref_val = r.get(ref_name, {}).get('channel_use') or r.get(ref_name, {}).get('total_bits', 0)
        tgt_val = r.get(target_name, {}).get('channel_use') or r.get(target_name, {}).get('total_bits', 0)
        if ref_val > 0 and tgt_val > 0 and abs(tgt_val - ref_val) / ref_val <= tol:
            matched.append(r)
        else:
            unmatched.append(r)
    return matched, unmatched


def _q1_floor_threshold(value=None):
    """Payload truncation threshold."""
    if value is not None:
        return float(value)
    import implementation.source_coding.rate_allocation as _ra
    return float(_ra.rd_v2_R_bounds('deg')[0]) if _ra.RD_MODEL == 'v2' else 0.0075


def _install_waterfilling_cache():
    """Caches the water-filling of the AttentionJPEGV3/V4 codecs (attention_map_to_quality_map_waterfilling_v3 in
    implementation.source_coding.AttentionJPEGV3) for identical (H, W, R_total, patch_w, block_attn)."""
    import implementation.source_coding.AttentionJPEGV3 as _AJ3
    from implementation.source_coding.rate_allocation import (
        attention_map_to_quality_map_waterfilling_v3 as _orig_wf,
    )

    _cache: dict = {}

    def _cached_wf(H, W, attention_map, R_total, *, block_attn, **kwargs):
        import implementation.source_coding.rate_allocation as _ra
        key = (H, W, float(R_total), np.asarray(attention_map).tobytes(), np.asarray(block_attn).tobytes(),
               _ra.RD_MODEL, tuple(sorted(kwargs.items())))
        if key not in _cache:
            if len(_cache) > 64:
                _cache.clear()
            _cache[key] = _orig_wf(H, W, attention_map, R_total, block_attn=block_attn, **kwargs)
        return _cache[key]

    _AJ3.attention_map_to_quality_map_waterfilling_v3 = _cached_wf


def main():
    parser = argparse.ArgumentParser(description='Semantic Communication Classification Experiment')
    parser.add_argument('--image-dir', type=str, default="data/sampled-imagenet")
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--num-classes', type=int, default=None,
                        help='number of randomly selected classes; all images of these classes are used (reproducible by seed)')
    parser.add_argument('--metadata', type=str, default='data/sampled_imagenet_metadata.json')
    parser.add_argument('--output-dir', type=str, default=os.environ.get('TGSSCC_OUT', 'outputs'),
                        help='output root (default: outputs). With --exp-name, results go to a subfolder')
    parser.add_argument('--exp-name', type=str, default=None,
                        help='experiment folder name, e.g., fig3b_snr_sweep')
    parser.add_argument('--seed', type=int, default=42,
                        help='image sampling seed (not used with --image-list)')
    parser.add_argument('--image-list', type=str, default=None,
                        help='fixed image list JSON (from --dump-image-list). Skips sampling and the size filter')
    parser.add_argument('--dump-image-list', type=str, default=None,
                        help='save the final image list after sampling and size filtering as JSON, then exit')
    parser.add_argument('--image-limit', type=int, default=None,
                        help='use only N evenly spaced images of --image-list (for timing and debugging)')
    parser.add_argument('--qmap-over-channel', action=argparse.BooleanOptionalAction, default=True,
                        help='send the quality map of v2 (opt) over the channel (UEP tier 0) and count its '
                             'channel uses (default: on). With --no-qmap-over-channel, the map is lossless and free')
    parser.add_argument('--qmap-code-rate', type=float, default=None,
                        help='code rate of the quality map for all schemes (v2, v2_std). '
                             'Default: v2 uses the UEP tier-0 rate, v2_std its own payload rate. '
                             'Rule: matched -> first UEP rate, mismatch -> second UEP rate')
    parser.add_argument('--patch-repair', choices=['none', 'bilinear', 'both'], default='none',
                        help='bilinear repair of patches whose CRC failed. both = classify no repair (main result) and repair '
                             'from the same received bits')
    parser.add_argument('--ntscc-ckpt', type=str, default=None,
                        help='replace the NTSCC checkpoint (state_dict) path (for task-NTSCC evaluation). '
                             'Default: the usual rule (10 dB, or --ntscc-snr-matched)')
    parser.add_argument('--ref-cu-json', type=str, default=None,
                        help='instead of rerunning the reference scheme (TG-SSCC), use the per-image '
                             'attentionv2_compressed.channel_use of this result JSON as the NTSCC rate-matching target')
    parser.add_argument('--ntscc-ideal-side-info', action='store_true', default=False,
                        help='for NTSCC schemes, also decode the same noisy payload with exact symbol-length side info and '
                             'store it in entry["ideal_side_info"] (the main result is unchanged)')
    parser.add_argument('--repair-unit', choices=['patch', 'component'], default='patch',
                        help='patch: interpolate the whole patch (RGB) if any component is lost; '
                             'component: interpolate only the lost YCbCr components of the patch')
    parser.add_argument('--v2std-match-cu', action='store_true', default=False,
                        help='match v2_std to the channel uses of TG-SSCC (bisection on R_total). '
                             'Default: off -> same R_total as TG-SSCC (same source payload, only the channel protection differs)')
    parser.add_argument('--n-bisect', type=int, default=8,
                        help='v2_std: number of bisection steps on R_total to match the channel uses of TG-SSCC')
    parser.add_argument('--std-r-lo', type=float, default=0.0002, help='v2_std bisection lower bound')
    parser.add_argument('--std-r-hi', type=float, default=0.1, help='v2_std bisection upper bound')
    parser.add_argument('--channel-seed', type=int, default=None,
                        help='channel noise seed (torch.manual_seed). If not given, random for each run')

    parser.add_argument('--visualize', action='store_true',
                        help='visualize the reconstruction of a single image (instead of a batch run)')
    parser.add_argument('--image', type=str, default=None,
                        help='image path for --visualize (default: first image of the dataset)')
    parser.add_argument('--save-vis', type=str, default='./outputs/classification/visualization/recon_imgs.png',
                        help='output path (.png) of the reconstruction visualization')
    parser.add_argument('--save-map-dir', type=str, default='./outputs/classification/visualization',
                        help='directory for the quality-map visualizations (attention, V1/V3 quality maps)')

    parser.add_argument('--quality-min', type=int, default=10)
    parser.add_argument('--quality-max', type=int, default=20)
    parser.add_argument('--attn-threshold', type=float, default=0.006)
    parser.add_argument('--attn-keep-top-frac', type=float, default=0.3,
                        help='Fraction (0..1) of keep patches assigned quality_max')
    parser.add_argument('--quality-degrade-blk1', type=int, default=50)

    parser.add_argument('--uniform-match-rate', action='store_true', default=False,
                        help='match V1 and uniform JPEG bits to V3 (v3 must come first in --methods)')
    parser.add_argument('--uniform-quality', type=int, default=30,
                        help='fixed quality when --uniform-match-rate is not used (default: 30)')
    parser.add_argument('--match-tol', type=float, default=0.10,
                        help='tolerance of the --uniform-match-rate quality search (default: 0.10 = 10%%)')

    parser.add_argument('--no-filter-size-outliers', action='store_true', default=False,
                        help='disable the image-size outlier filter')
    parser.add_argument('--size-outlier-sigma', type=float, default=2.0,
                        help='standard-deviation multiple of the size filter (default: 2.0)')

    parser.add_argument('--r-total', type=float, default=0.08,
                        help='target rate R_total of Attention JPEG (V2/V3/V4: compression ratio relative to quality 100, also used by V1 water-filling; default: 0.08)')
    parser.add_argument('--attn-power', type=float, default=1.0,
                        help='power of the block attention score (>1 amplifies differences; default: 1.0)')
    parser.add_argument('--no-attn-interp', dest='attn_interp', action='store_false', default=True,
                        help='assign V1/V3 attention to blocks by nearest patch instead of bilinear interpolation')
    parser.add_argument('--relevance-norm', choices=['entropy', 'floor'], default='entropy',
                        help='concentration handling of rel_/ch_ relevance. entropy = floor, then a per-image power that '
                             'matches the normalized entropy of the rollout (default). floor = floor only')
    parser.add_argument('--relevance-floor', type=float, default=0.01,
                        help='relevance floor (fraction of the maximum, default 0.01)')
    parser.add_argument('--no-opt', dest='opt', action='store_false', default=True,
                        help='disable the V1/V2 optimization: V2 -> parameter-based, V1 -> two-level quality-min/max')

    parser.add_argument(
        '--methods', nargs='+', default=['v2', 'v1'],
        choices=['v3', 'v2', 'v2_std', 'v1', 'v4', 'v4_norst', 'random', 'uniform',
                 'ntscc', 'ntscc_index', 'ntscc_index_attn',
                 'rel_random', 'rel_gradcam', 'rel_places', 'rel_sr', 'rel_ntscc', 'ch_random', 'ch_reverse', 'ch_places', 'ch_gradcam', 'ch_sr'],
        help='compression schemes to run (default: v2 v1), e.g., --methods v2 v1 ntscc uniform. '
             'v4 = SOF0+RSTn framing with RST markers, v4_norst = the same without RST markers '
             '(both together give an A/B comparison of RST markers under the same noise)',
    )

    parser.add_argument('--ntscc-quality', type=int, default=1, choices=[1, 2, 3, 4],
                        help='NTSCC quality level 1-4 (1 = lowest CBR, 4 = highest CBR; default: 1)')
    parser.add_argument('--ntscc-idx-code-rate', type=float, default=0.5,
                        help='polar code rate for the ntscc_index indexes (default: 0.5)')
    parser.add_argument('--ntscc-side-info', action=argparse.BooleanOptionalAction, default=False,
                        help='use the fine-tuned side-info checkpoint (default: False)')
    parser.add_argument('--ntscc-snr-matched', action=argparse.BooleanOptionalAction, default=False,
                        help='use the checkpoint trained for the channel SNR (default: False = always the 10 dB model)')
    parser.add_argument('--ntscc-attn-alpha', type=float, default=1.0,
                        help='NTSCC attention-guided rate allocation power exponent. '
                             '0=entropy only, 1=linear, >1=amplify differences (default: 1.0)')
    parser.add_argument('--ntscc-eta-search', action='store_true',
                        help='when rate matching, bisection on eta to use the largest eta with actual CU <= reference CU '
                             '(default: linear scaling + clip at 2.0)')
    parser.add_argument('--ntscc-eta-max', type=float, default=1000.0,
                        help='upper bound of eta for --ntscc-eta-search (default 1000, i.e., practically all patches at the maximum rate)')
    parser.add_argument('--ntscc-eta', type=float, default=None,
                        help='set the NTSCC eta directly (default: value of the checkpoint). '
                             'Larger -> higher CBR, smaller -> lower CBR (e.g., 0.1-0.5)')
    parser.add_argument('--r-total-q1-threshold', type=float, default=None,
                        help='lower bound of r-total corresponding to the lowest codec rate (all degraded, lowest quality). Below it, '
                             'proportional truncation is applied. Default: from the R-D model (v2: degrade Q2 rate ~ 0.0036, v1: 0.0075)')

    parser.add_argument('--channel', action='store_true',
                        help='enable the channel simulation (5G polar + QAM + AWGN)')
    parser.add_argument('--polar-n', type=int, default=256,
                        help='polar codeword length N (default: 256)')
    parser.add_argument('--polar-k', type=int, default=128,
                        help='polar information bits K (default: 128)')
    parser.add_argument('--list-size', type=int, default=8,
                        help='SCL decoder list size (default: 8)')
    parser.add_argument('--snr-db', type=float, default=2.5,
                        help='channel SNR [dB] = Es/N0 (default: 2.5)')
    parser.add_argument('--modulation', type=str, default='4QAM',
                        choices=['4QAM', '16QAM'],
                        help='modulation (default: 4QAM)')
    parser.add_argument('--device', type=str, default='auto',
                        help='CommSystem device: "auto", "cpu", "cuda", "cuda:0" (default: auto)')

    parser.add_argument('--uep', action='store_true', default=False,
                        help='UEP channel coding: fixed N, 3 tiers with different code rates (1/4, 2/4, 3/4)')
    parser.add_argument('--uep-code-rates', nargs=3, type=float,
                        default=[0.25, 0.5, 0.75],
                        help='code rates of the 3 UEP tiers (default: 0.25 0.5 0.75, ascending)')

    args = parser.parse_args()
    args.polar_decoder = 'cpu' if os.environ.get('POLAR_CPU_DECODER') == '1' else 'gpu'

    _install_waterfilling_cache()

    np.random.seed(args.seed)
    if args.channel_seed is not None:
        torch.manual_seed(args.channel_seed)
    else:
        torch.seed()

    if args.image_list:
        with open(args.image_list) as f:
            _lst = json.load(f)
        image_paths = [os.path.abspath(e['path']) for e in _lst['images']]
        true_labels = [e['label'] for e in _lst['images']]
        print(f"Image list: {args.image_list} → {len(image_paths)} images")
        if args.image_limit and args.image_limit < len(image_paths):
            _idx = np.linspace(0, len(image_paths) - 1, args.image_limit).round().astype(int)
            image_paths = [image_paths[k] for k in _idx]
            true_labels = [true_labels[k] for k in _idx]
            print(f"  --image-limit: using {len(image_paths)} evenly spaced images")
    else:
        print(f"Loading images from: {args.image_dir}")
        image_paths = load_image_paths_from_dir(args.image_dir)
        print(f"Found {len(image_paths)} images")
        if not image_paths:
            print("Error: No images found!")
            return

        image_to_label = load_labels_from_metadata(args.metadata)
        if image_to_label is not None:
            true_labels = [image_to_label.get(os.path.abspath(p)) for p in image_paths]
            matched = sum(1 for l in true_labels if l is not None)
            print(f"Loaded labels: {matched}/{len(image_paths)} matched")
        else:
            print("No metadata found, running without ground-truth labels")
            true_labels = None

        if args.num_classes is not None and true_labels is not None:
            from collections import defaultdict
            class_to_indices = defaultdict(list)
            for i, lbl in enumerate(true_labels):
                if lbl is not None:
                    class_to_indices[lbl].append(i)
            all_classes    = sorted(class_to_indices.keys())
            n_sel          = min(args.num_classes, len(all_classes))
            animal_classes = [c for c in all_classes if c <= 397]
            other_classes  = [c for c in all_classes if c > 397]
            if n_sel <= len(animal_classes):
                selected = set(np.random.choice(animal_classes, n_sel, replace=False))
            else:
                n_other  = n_sel - len(animal_classes)
                selected = set(animal_classes) | set(np.random.choice(other_classes, n_other, replace=False))
            keep = [i for i, lbl in enumerate(true_labels) if lbl in selected]
            image_paths = [image_paths[i] for i in keep]
            true_labels = [true_labels[i] for i in keep]
            print(f"Selected {n_sel} classes → {len(image_paths)} images")

        if args.num_samples and args.num_samples < len(image_paths):
            indices = np.random.choice(len(image_paths), args.num_samples, replace=False)
            image_paths = [image_paths[i] for i in sorted(indices)]
            if true_labels:
                true_labels = [true_labels[i] for i in sorted(indices)]
            print(f"Sampled {args.num_samples} images")

        if not args.no_filter_size_outliers and len(image_paths) > 1:
            image_paths, true_labels = _filter_size_outliers(
                image_paths, true_labels, sigma=args.size_outlier_sigma
            )

    if args.dump_image_list:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_image_list)), exist_ok=True)
        with open(args.dump_image_list, 'w') as f:
            json.dump({
                'source': {k: getattr(args, k) for k in
                           ('image_dir', 'metadata', 'seed', 'num_classes', 'num_samples',
                            'no_filter_size_outliers', 'size_outlier_sigma')},
                'num_images': len(image_paths),
                'images': [{'path': os.path.relpath(p), 'label': l}
                           for p, l in zip(image_paths, true_labels or [None] * len(image_paths))],
            }, f, indent=1)
        print(f"Image list saved: {args.dump_image_list} ({len(image_paths)} images)")
        return

    method_map = {
        'v3':      lambda: AttentionJPEGV3Method(R_total=args.r_total, use_attn_interp=args.attn_interp,
                                                attn_power=args.attn_power),
        'v2':      lambda: AttentionJPEGV2Method(
                       opt=args.opt,
                       r_total=args.r_total,
                       use_attn_interp=args.attn_interp,
                       quality_min=args.quality_min,
                       quality_max=args.quality_max,
                       attn_threshold=args.attn_threshold,
                       keep_top_frac=args.attn_keep_top_frac,
                       quality_degrade_blk1=args.quality_degrade_blk1,
                       attn_power=args.attn_power,
                   ),
        'v2_std':  lambda: AttentionJPEGV2StdMethod(
                       attn_power=args.attn_power, use_attn_interp=args.attn_interp,
                       n_bisect=args.n_bisect, r_lo=args.std_r_lo, r_hi=args.std_r_hi),
        'v1':      lambda: AttentionJPEGV1Method(
                       R_total=args.r_total,
                       match_rate=args.uniform_match_rate,
                       reference_method_name=[
                           AttentionJPEGV3Method.name,
                           AttentionJPEGV2Method.name,
                       ],
                       use_attn_interp=args.attn_interp,
                       opt=args.opt,
                       quality_min=args.quality_min,
                       quality_max=args.quality_max,
                       keep_top_frac=args.attn_keep_top_frac,
                   ),
        **{f'rel_{k}': (lambda k=k: RelevanceV2Method(
                       k, r_total=args.r_total, use_attn_interp=args.attn_interp, attn_power=args.attn_power))
           for k in ('random', 'gradcam', 'places', 'sr', 'ntscc')},
        **{f'ch_{k}': (lambda k=k: ChannelOrderV2Method(
                       k, r_total=args.r_total, use_attn_interp=args.attn_interp, attn_power=args.attn_power))
           for k in ('random', 'reverse', 'places', 'gradcam', 'sr')},
        'v4':      lambda: _make_v4_method(args, use_rst_marker=True),
        'v4_norst': lambda: _make_v4_method(args, use_rst_marker=False),
        'random':  lambda: RandomJPEGMethod(),
        'uniform': lambda: UniformJPEGMethod(
                       reference_method_name=(
                           [
                               'attentionv4_rst_on',
                               'attentionv4_rst_off',
                               AttentionJPEGV3Method.name,
                               AttentionJPEGV2Method.name,
                               AttentionJPEGV1Method.name,
                           ] if args.uniform_match_rate
                           else AttentionJPEGV1Method.name
                       ),
                       fixed_quality=None if args.uniform_match_rate else args.uniform_quality,
                   ),
        'ntscc':       lambda: NTSCCMethod(
                           quality=args.ntscc_quality,
                           snr_db=args.snr_db,
                           channel_enabled=args.channel,
                           match_rate=args.uniform_match_rate,
                           use_side_info=args.ntscc_side_info,
                           attn_alpha=args.ntscc_attn_alpha,
                           eta_override=args.ntscc_eta,
                           snr_matched=args.ntscc_snr_matched,
                       ),
        'ntscc_index': lambda: NTSCCIndexMethod(
                           quality=args.ntscc_quality,
                           snr_db=args.snr_db,
                           channel_enabled=args.channel,
                           match_rate=args.uniform_match_rate,
                           use_side_info=False,
                           idx_code_rate=args.ntscc_idx_code_rate,
                           attn_alpha=0.0,
                           eta_override=args.ntscc_eta,
                           snr_matched=args.ntscc_snr_matched,
                       ),
        'ntscc_index_attn': lambda: NTSCCIndexAttnMethod(
                           quality=args.ntscc_quality,
                           snr_db=args.snr_db,
                           channel_enabled=args.channel,
                           match_rate=args.uniform_match_rate,
                           use_side_info=False,
                           idx_code_rate=args.ntscc_idx_code_rate,
                           attn_alpha=args.ntscc_attn_alpha if args.ntscc_attn_alpha > 0.0 else 1.0,
                           eta_override=args.ntscc_eta,
                           snr_matched=args.ntscc_snr_matched,
                       ),
    }
    if ('ntscc' in args.methods or 'ntscc_index' in args.methods
            or 'ntscc_index_attn' in args.methods) and not args.channel:
        raise SystemExit(
            "[error] NTSCC is a JSCC scheme with a built-in channel. Use it together with --channel.\n"
            "e.g.: python run_classification.py --methods v2 ntscc --channel --snr-db 10 ..."
        )

    if args.uniform_match_rate:
        _ORDERED = ['v4', 'v4_norst', 'v2', 'v2_std', 'v1', 'random', 'uniform',
                    'ntscc', 'ntscc_index', 'ntscc_index_attn', 'rel_random', 'rel_gradcam', 'rel_places', 'rel_sr', 'rel_ntscc', 'ch_random', 'ch_reverse', 'ch_places', 'ch_gradcam', 'ch_sr']
        args.methods = [m for m in _ORDERED if m in args.methods]
        print(f"[uniform-match-rate] method order adjusted: {args.methods}")

    methods = [method_map[name]() for name in args.methods]
    if args.qmap_over_channel:
        for _m in methods:
            _enable_qmap_over_channel(_m)

    print(f"\nMethods: {[m.display_name for m in methods]}")

    channel = None
    channel_std = None
    if args.channel:
        from implementation.awgn_channel.comm_system import CommSystem, UEPChannelSet
        if args.uep and ('v3' in args.methods or ('v2' in args.methods and args.opt)
                         or any(n.startswith(('rel_', 'ch_')) for n in args.methods)
                         or 'v4' in args.methods or 'v4_norst' in args.methods):
            channel = UEPChannelSet(
                blocklength=args.polar_n,
                code_rates=args.uep_code_rates,
                list_size=args.list_size,
                snr_db=args.snr_db,
                modulation=args.modulation,
                device=args.device,
            )
            channel_std = CommSystem(
                K=args.polar_k,
                N=args.polar_n,
                list_size=args.list_size,
                snr_db=args.snr_db,
                modulation=args.modulation,
                device=args.device,
            )
            print(f"Channel (UEP): {channel}")
            print(f"  Fallback (non-UEP): Polar5G(K={args.polar_k}, N={args.polar_n})"
                  f" + {args.modulation} + SNR={args.snr_db:.1f}dB")
        else:
            channel = CommSystem(
                K=args.polar_k,
                N=args.polar_n,
                list_size=args.list_size,
                snr_db=args.snr_db,
                modulation=args.modulation,
                device=args.device,
            )
            print(f"Channel: Polar5G(K={args.polar_k}, N={args.polar_n}, L={args.list_size})"
                  f" + {args.modulation} + AWGN(SNR={args.snr_db:.1f}dB)"
                  f" on {channel.device}")

    import implementation.source_coding.rate_allocation as _ra
    args.r_total_q1_threshold = _q1_floor_threshold(args.r_total_q1_threshold)
    args.rd_model = _ra.RD_MODEL
    experiment = CompressionExperiment(methods=methods, channel=channel, channel_std=channel_std,
                                        modulation=args.modulation,
                                        uniform_match_rate=args.uniform_match_rate,
                                        r_total_q1_threshold=_q1_floor_threshold(args.r_total_q1_threshold))
    if args.channel:
        if isinstance(channel, UEPChannelSet):
            experiment.qmap_channel = channel.channels[0]
            _qch = channel.channels[0]
            print(f"  QMap Channel: UEP tier-0"
                  f" (K={_qch.K}, N={_qch.N}, rate={channel.code_rates[0]:.3f})"
                  f" + {args.modulation} + SNR={args.snr_db:.1f}dB")
        else:
            experiment.qmap_channel = channel
            print(f"  QMap Channel: standard"
                  f" (K={channel.K}, N={channel.N}, rate={channel.K/channel.N:.3f})"
                  f" + {args.modulation} + SNR={args.snr_db:.1f}dB")

    experiment.v2std_qmap_channel = None
    if args.qmap_code_rate is not None and args.channel:
        from implementation.awgn_channel.comm_system import CommSystem
        _Kq = round(args.polar_n * args.qmap_code_rate)
        experiment.qmap_channel = CommSystem(K=_Kq, N=args.polar_n, list_size=args.list_size,
                                             snr_db=args.snr_db, modulation=args.modulation,
                                             device=args.device)
        experiment.v2std_qmap_channel = experiment.qmap_channel
        print(f"  QMap channel (--qmap-code-rate): K={_Kq}, N={args.polar_n}, "
              f"rate={_Kq/args.polar_n:.3f} (v2/v2_std)")

    experiment.patch_repair = args.patch_repair
    _rel_kinds = sorted({n.split('_', 1)[1] for n in args.methods if n.startswith(('rel_', 'ch_'))}
                        & {'random', 'gradcam', 'places', 'sr', 'ntscc'} | ({'random'} if 'ch_random' in args.methods else set()))
    if any(n.startswith(('rel_', 'ch_')) for n in args.methods):
        from utils.relevance_estimators import RelevanceBank
        experiment.relevance_bank = RelevanceBank(_rel_kinds, norm=args.relevance_norm,
                                                  floor_frac=args.relevance_floor,
                                                  device='cuda' if torch.cuda.is_available() else 'cpu')
        experiment.rel_seed = args.channel_seed if args.channel_seed is not None else 0
        print(f"  relevance: {_rel_kinds}, norm={args.relevance_norm}, floor={args.relevance_floor}, "
              f"seed={experiment.rel_seed}")
    for _m in methods:
        if isinstance(_m, NTSCCIndexMethod):
            _m.also_ideal = args.ntscc_ideal_side_info
            _m.eta_search = args.ntscc_eta_search
            _m.eta_max = args.ntscc_eta_max
        if isinstance(_m, NTSCCMethod) and args.ntscc_ckpt:
            _m.ckpt_override = args.ntscc_ckpt
    if args.ref_cu_json:
        _pi = json.load(open(args.ref_cu_json))['per_image']
        experiment.ref_cu = {r['image']: r['attentionv2_compressed']['channel_use'] for r in _pi}
        print(f"  Reference CU: {args.ref_cu_json} ({len(experiment.ref_cu)} images)")
    experiment.repair_unit = args.repair_unit
    if any(isinstance(_m, AttentionJPEGV2StdMethod) for _m in methods):
        if not (args.channel and args.uep):
            raise ValueError('v2_std requires --channel --uep (it uses the second UEP tier rate)')
        if 'v2' not in args.methods or args.methods.index('v2') > args.methods.index('v2_std'):
            raise ValueError('v2_std must come after v2 in --methods')
        from implementation.awgn_channel.comm_system import CommSystem
        _K = args.polar_k
        experiment.v2std_channel = CommSystem(K=_K, N=args.polar_n, list_size=args.list_size,
                                              snr_db=args.snr_db, modulation=args.modulation,
                                              device=args.device)
        experiment.v2std_match_cu = args.v2std_match_cu
        experiment.v2std_r_total = args.r_total
        print(f"  v2_std Channel: Polar5G(K={_K}, N={args.polar_n}, rate={_K/args.polar_n:.3f}) "
              f"(same rate as JPEG + Polar, map at the same rate; "
              f"{'R_total matched to TG-SSCC channel uses by bisection' if args.v2std_match_cu else f'R_total={args.r_total} fixed (same source payload as TG-SSCC)'})")

    if args.visualize:
        for _m in methods:
            if isinstance(_m, NTSCCMethod):
                print("Pre-loading NTSCC model...", flush=True)
                _m._ensure_model()
                print("NTSCC model ready.", flush=True)
                break
        img_path = args.image or image_paths[0]
        if args.save_map_dir:
            experiment.visualize_single_image(img_path, save_dir=args.save_map_dir)
        experiment.visualize_reconstructions(img_path, save_path=args.save_vis)
        return

    nc_tag      = f'nc{args.num_classes}' if args.num_classes is not None else 'ncAll'
    ns_tag      = f'ns{args.num_samples}' if args.num_samples is not None else f'ns{len(image_paths)}'
    seed_tag    = f'seed{args.seed}'
    r_tag       = f'r{args.r_total}'
    channel_tag = (f'_ch_N{args.polar_n}K{args.polar_k}L{args.list_size}_snr{args.snr_db:.1f}dB'
                   if args.channel else '')
    uep_tag     = ('_uep' + '-'.join(f'{r:g}' for r in args.uep_code_rates)) if args.uep else ''
    if args.image_list:
        nc_tag = 'list' + os.path.splitext(os.path.basename(args.image_list))[0]
        ns_tag = f'n{len(image_paths)}'
    cs_tag      = f'_cs{args.channel_seed}' if args.channel_seed is not None else ''
    out_dir     = os.path.join(args.output_dir, args.exp_name) if args.exp_name else args.output_dir
    results_path = os.path.join(
        out_dir,
        f'results_{nc_tag}_{ns_tag}_{seed_tag}_{r_tag}{channel_tag}{uep_tag}{cs_tag}.json'
    )

    def _checkpoint(partial_results):
        partial_metrics = experiment.compute_metrics(partial_results)
        experiment.save_results(partial_results, partial_metrics, results_path, vars(args))
        print(f"[checkpoint] saved {len(partial_results)} images -> {results_path}")

    results = experiment.run_batch(
        image_paths, true_labels=true_labels,
        checkpoint_fn=_checkpoint, checkpoint_every=100,
    )

    metrics = experiment.compute_metrics(results)
    print(f"\n{'='*60}\n All images: {len(results)}\n{'='*60}")
    experiment.print_metrics(metrics)

    if args.uniform_match_rate:
        ref_name = AttentionJPEGV2Method.name
        target_name = AttentionJPEGV1Method.name
        has_ref = any(ref_name in r for r in results)
        has_tgt = any(target_name in r for r in results)
        if has_ref and has_tgt:
            tol = args.match_tol
            matched, unmatched = _split_by_match_quality(results, ref_name, target_name, tol)
            tol_pct = int(tol * 100)

            print(f"\n{'='*60}\n Images with matched bytes: {len(matched)}"
                  f"  (V1-V2 difference <= {tol_pct}%)\n{'='*60}")
            if matched:
                experiment.print_metrics(experiment.compute_metrics(matched))
            else:
                print("  (none)")

            print(f"\n{'='*60}\n Images with unmatched bytes: {len(unmatched)}"
                  f"  (V1-V2 difference > {tol_pct}%)\n{'='*60}")
            if unmatched:
                experiment.print_metrics(experiment.compute_metrics(unmatched))
            else:
                print("  (none)")

    experiment.save_results(results, metrics, results_path, vars(args))


if __name__ == "__main__":
    main()
