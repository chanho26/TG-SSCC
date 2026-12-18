"""NTSCC and TG-JSCC in the common method interface of the experiments.

Input: image, rate budget, channel SNR.
Output: received image and channel use.
"""

import os

import numpy as np
import torch

from implementation.source_coding.methods import (
    BaseCompressionMethod, AttentionJPEGV2Method, AttentionJPEGV3Method,
)


class NTSCCMethod(BaseCompressionMethod):
    """NN-based JSCC via NTSCC (Nonlinear Transform Source-Channel Coding)."""

    name = "ntscc_compressed"
    display_name = "NTSCC (NN-based JSCC)"

    CHECKPOINT_DIR_WITHOUT_Z  = "PSNR_10dB_without_z"
    CHECKPOINT_DIR_WITH_Z     = "PSNR_10dB_with_z_side_info"

    @staticmethod
    def checkpoint_root() -> str:
        """implementation/jscc/checkpoints, or the folder given by NTSCC_CKPT_DIR."""
        return os.environ.get('NTSCC_CKPT_DIR') or os.path.join(os.path.dirname(__file__), "checkpoints")
    NTSCC_CODE_DIR = "NTSCC"

    def _ckpt_dir_without_z(self) -> str:
        """Return SNR-specific checkpoint dir (snr_matched=True) or always 10dB (snr_matched=False)."""
        if not self.snr_matched:
            return self.CHECKPOINT_DIR_WITHOUT_Z
        snr_int = int(round(self.snr_db))
        candidate = f"PSNR_{snr_int}dB_without_z"
        full = os.path.join(self.checkpoint_root(), candidate)
        if os.path.isdir(full):
            return candidate
        raise FileNotFoundError(
            f"{full} not found. The SNR-matched NTSCC model is obtained by fine-tuning the 10 dB model "
            f"(implementation/jscc/NTSCC/finetune_snr.py --quality 1 --snr {snr_int}; see README).")

    def __init__(self, quality: int = 2, snr_db: float = 10.0,
                 channel_enabled: bool = True, match_rate: bool = False,
                 use_side_info: bool = False, attn_alpha: float = 0.0,
                 eta_override: float = None, snr_matched: bool = False):
        self.quality                = quality
        self.snr_db                 = snr_db
        self.channel_enabled        = channel_enabled
        self.match_rate             = match_rate
        self.use_side_info          = use_side_info
        self.attn_alpha             = attn_alpha
        self.eta_override           = eta_override
        self.snr_matched            = snr_matched
        self.reference_method_names = [AttentionJPEGV2Method.name, AttentionJPEGV3Method.name]
        self._model                 = None
        self._device                = None
        self._default_eta           = None

    def _ensure_model(self):
        if self._model is not None:
            return
        import sys, warnings

        ntscc_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), self.NTSCC_CODE_DIR)
        )

        _old_path = sys.path[:]
        sys.path = [ntscc_dir] + [p for p in sys.path if p != ntscc_dir]

        _conflict = ('utils', 'config', 'net', 'channel', 'layer', 'loss', 'data')
        _saved = {k: sys.modules.pop(k) for k in list(sys.modules)
                  if k.split('.')[0] in _conflict}

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from net.NTSCC_Hyperior import NTSCC_Hyperprior
                import config as ntscc_cfg_mod
        finally:
            sys.path = _old_path
            for k in [k for k in sys.modules if k.split('.')[0] in _conflict]:
                sys.modules.pop(k)
            sys.modules.update(_saved)

        cfg = ntscc_cfg_mod.config()
        chan_snr = self.snr_db if self.channel_enabled else 100.0
        cfg.channel       = {"type": "awgn", "chan_param": chan_snr}
        cfg.use_side_info = self.use_side_info
        cfg.device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg.logger        = None

        self._device = cfg.device
        net = NTSCC_Hyperprior(cfg)

        if self.use_side_info:
            ckpt_dir  = self.CHECKPOINT_DIR_WITH_Z
            ckpt_name = f"ntscc_hyperprior_quality_{self.quality}_side_info.pth"
        else:
            ckpt_dir  = self._ckpt_dir_without_z()
            ckpt_name = f"ntscc_hyperprior_quality_{self.quality}_psnr.pth"

        ckpt_path = os.path.join(self.checkpoint_root(), ckpt_dir, ckpt_name)
        if getattr(self, 'ckpt_override', None):
            ckpt_path = self.ckpt_override
            print(f"[NTSCCMethod] checkpoint override: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=self._device)

        ckpt_filtered = {k: v for k, v in ckpt.items() if 'attn_mask' not in k}
        missing, unexpected = net.load_state_dict(ckpt_filtered, strict=False)
        non_mask_issues = [k for k in missing if 'attn_mask' not in k]
        if non_mask_issues:
            print(f"[NTSCCMethod] missing state_dict keys (except attn_mask): {non_mask_issues}")
        net.to(self._device).eval()
        self._model = net
        if self.eta_override is not None:
            self._model.eta = float(self.eta_override)

    def encode(self, img_array, attention_rollout, H, W, context=None):
        """img_array (H,W,3) uint8 → encode + AWGN channel → payload dict."""
        self._ensure_model()
        from PIL import Image as _PIL

        if self._default_eta is None:
            self._default_eta = float(self._model.eta)

        pil_256 = _PIL.fromarray(img_array).resize((256, 256), _PIL.Resampling.LANCZOS)
        import torchvision.transforms.functional as TF
        x = TF.to_tensor(pil_256).unsqueeze(0).to(self._device)

        with torch.no_grad():
            if self.attn_alpha > 0.0:
                _, cbr_y, x_hat = self._model.forward_attn_rate(
                    x, attention_rollout, attn_alpha=self.attn_alpha
                )
            else:
                _, _, _, _, cbr_y, _, x_hat = self._model(x)

        if self.match_rate and context and self.attn_alpha == 0.0:
            base_cu = int((float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y))
                          * 256 * 256 * 3)
            target_cu = 0
            for ref in self.reference_method_names:
                target_cu = context.get(ref, {}).get('channel_use', 0)
                if target_cu > 0:
                    break
            if target_cu > 0 and base_cu > 0:
                import math as _math
                _n_ch = len(self._model.config.multiple_rate)
                _snr  = 10 ** (self._model.channel.chan_param / 10)
                _z_cu = (192 * 4 * 4) // 2
                _msk  = _math.ceil(16 * 16 * _math.log2(_n_ch) / _math.log2(1 + _snr))
                _base_y   = max(1, base_cu - _z_cu - _msk)
                _target_y = max(0, target_cu - _z_cu - _msk)
                scale      = _target_y / _base_y
                target_eta = float(np.clip(self._default_eta * scale, 0.02, 2.0))
                self._model.eta = target_eta
                with torch.no_grad():
                    _, _, _, _, cbr_y, _, x_hat = self._model(x)
                self._model.eta = self._default_eta

        recon_256 = (x_hat[0].cpu().clamp(0.0, 1.0)
                     .numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        recon = np.array(_PIL.fromarray(recon_256).resize((W, H), _PIL.Resampling.LANCZOS))

        cbr_val = float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y)
        actual_channel_uses = int(cbr_val * 256 * 256 * 3)

        channel_uses = actual_channel_uses
        if self.match_rate and context:
            for _ref in self.reference_method_names:
                _tgt = context.get(_ref, {}).get('channel_use', 0)
                if _tgt > 0:
                    if _tgt > actual_channel_uses:
                        channel_uses = _tgt
                    break

        return {
            "recon":         recon,
            "channel_uses":  channel_uses,
            "actual_channel_uses": actual_channel_uses,
            "cbr":           cbr_val,
        }

    def decode(self, payload):
        return payload["recon"]

    def count_bits(self, payload, bits_per_symbol: int = 2):
        """channel_uses × bits_per_symbol  (4QAM → 2, 16QAM → 4)."""
        return payload["channel_uses"] * bits_per_symbol

    def to_bitstream(self, payload):
        return b""

    def from_bitstream(self, payload, received):
        return payload


class NTSCCIndexMethod(NTSCCMethod):
    """NTSCC variant: indexes transmitted via Polar5G-coded 4QAM (no oracle, no z channel)."""

    name         = "ntscc_index"
    display_name = "NTSCC (Index + Polar)"

    def __init__(self, quality=2, snr_db=10.0, channel_enabled=True,
                 match_rate=False, use_side_info=False, idx_code_rate=0.5,
                 attn_alpha=0.0, eta_override=None, snr_matched=False):
        super().__init__(quality, snr_db, channel_enabled, match_rate, use_side_info,
                         attn_alpha=attn_alpha, eta_override=eta_override,
                         snr_matched=snr_matched)
        self.idx_code_rate    = idx_code_rate
        self._idx_comm_system = None
        self.also_ideal       = False

    def _ideal_fields(self, W, H):
        """Number of side-info errors in the last forward pass and the image decoded with ideal side info."""
        from PIL import Image as _PIL
        out = {"n_idx_err": getattr(self._model, '_n_idx_err', None)}
        xi = getattr(self._model, '_x_hat_ideal', None)
        if self.also_ideal and xi is not None:
            r256 = (xi[0].cpu().clamp(0.0, 1.0).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
            out["recon_ideal"] = np.array(_PIL.fromarray(r256).resize((W, H), _PIL.Resampling.LANCZOS))
        return out

    eta_search = False
    eta_max = 1000.0

    def _target_cu(self, context):
        for ref in self.reference_method_names:
            t = context.get(ref, {}).get('channel_use', 0)
            if t > 0:
                return t
        return 0

    def _idx_cu(self):
        import math as _math
        return _math.ceil(16 * 16 * 4 / self._idx_comm_system.K) * self._idx_comm_system.N // 2

    def _y_cu_fn(self, x, attention_rollout):
        m = self._model
        B, C, H, W = x.shape
        m.update_resolution(H, W)
        _, _, _, _, y, _, _, _ = m.forward_NTC(x, require_probs=True)
        scales, means = m.hs(m.ha(y)).chunk(2, 1)
        lik = m.feature_probs_based_Gaussian(y, means, scales).detach()
        use_attn = isinstance(self, NTSCCIndexAttnMethod)
        attn_latent = m._interp_attn(attention_rollout, B, H, W) if use_attn else None

        def f(eta):
            if use_attn:
                _, mask, _ = m.fe.forward_attn_rate(y, lik, eta=eta, attn_scores=attn_latent,
                                                    attn_alpha=self.attn_alpha)
            else:
                _, mask, _ = m.fe(y, lik, eta=eta)
            return int(mask.bool().sum().item()) // 2
        return f

    def _search_eta(self, x, attention_rollout, target_cu, n_iter=30):
        import math as _math
        f = self._y_cu_fn(x, attention_rollout)
        tgt_y = target_cu - self._idx_cu()
        lo, hi = 0.02, float(self.eta_max)
        if f(hi) <= tgt_y:
            return hi
        if f(lo) > tgt_y:
            return lo
        llo, lhi = _math.log(lo), _math.log(hi)
        for _ in range(n_iter):
            mid = 0.5 * (llo + lhi)
            if f(_math.exp(mid)) <= tgt_y:
                llo = mid
            else:
                lhi = mid
        return _math.exp(llo)

    def _encode_eta_search(self, x, attention_rollout, H, W, context):
        """Rate matching by eta search."""
        from PIL import Image as _PIL
        target_cu = self._target_cu(context)
        if target_cu <= 0:
            return None
        with torch.no_grad():
            eta = self._search_eta(x, attention_rollout, target_cu)
            pred_cu = self._y_cu_fn(x, attention_rollout)(eta) + self._idx_cu()
            self._model.eta = eta
            if isinstance(self, NTSCCIndexAttnMethod):
                _, cbr_y, x_hat = self._model.forward_attn_rate(x, attention_rollout,
                                                                attn_alpha=self.attn_alpha)
            else:
                _, cbr_y, x_hat = self._model.forward_index_channel(x)
            self._model.eta = self._default_eta
        recon_256 = (x_hat[0].cpu().clamp(0.0, 1.0).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        recon = np.array(_PIL.fromarray(recon_256).resize((W, H), _PIL.Resampling.LANCZOS))
        cbr_val = float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y)
        actual = int(cbr_val * 256 * 256 * 3)
        if abs(actual - pred_cu) > 2:
            print(f'[NTSCC eta-search] warning: predicted CU {pred_cu} != actual {actual}', flush=True)
        return {"recon": recon, "channel_uses": max(actual, target_cu), "actual_channel_uses": actual,
                "cbr": cbr_val, "eta": eta, **self._ideal_fields(W, H)}

    def _ensure_model(self):
        super()._ensure_model()
        if self._idx_comm_system is None:
            from implementation.awgn_channel.comm_system import CommSystem
            N   = 256
            K   = max(1, min(N - 1, round(N * self.idx_code_rate)))
            snr = float(self._model.channel.chan_param)
            self._idx_comm_system       = CommSystem(K=K, N=N, snr_db=snr, modulation="4QAM")
            self._model.idx_comm_system = self._idx_comm_system

    def encode(self, img_array, attention_rollout, H, W, context=None):
        self._ensure_model()
        from PIL import Image as _PIL
        import torchvision.transforms.functional as TF

        if self._default_eta is None:
            self._default_eta = float(self._model.eta)

        pil_256 = _PIL.fromarray(img_array).resize((256, 256), _PIL.Resampling.LANCZOS)
        x = TF.to_tensor(pil_256).unsqueeze(0).to(self._device)
        self._model.also_ideal_idx = self.also_ideal
        if self.eta_search and self.match_rate and context:
            _out = self._encode_eta_search(x, attention_rollout, H, W, context)
            if _out is not None:
                return _out

        with torch.no_grad():
            if self.attn_alpha > 0.0:
                _, cbr_y, x_hat = self._model.forward_attn_rate(
                    x, attention_rollout, attn_alpha=self.attn_alpha
                )
            else:
                _, cbr_y, x_hat = self._model.forward_index_channel(x)

        if self.match_rate and context and self.attn_alpha == 0.0:
            base_cu = int((float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y))
                          * 256 * 256 * 3)
            target_cu = 0
            for ref in self.reference_method_names:
                target_cu = context.get(ref, {}).get('channel_use', 0)
                if target_cu > 0:
                    break
            if target_cu > 0 and base_cu > 0:
                import math as _math
                _n_bits = 16 * 16 * 4
                _idx_cu = _math.ceil(_n_bits / self._idx_comm_system.K) * self._idx_comm_system.N // 2
                _base_y   = max(1, base_cu   - _idx_cu)
                _target_y = max(0, target_cu - _idx_cu)
                scale      = _target_y / _base_y
                target_eta = float(np.clip(self._default_eta * scale, 0.02, 2.0))
                self._model.eta = target_eta
                with torch.no_grad():
                    _, cbr_y, x_hat = self._model.forward_index_channel(x)
                self._model.eta = self._default_eta

        recon_256 = (x_hat[0].cpu().clamp(0.0, 1.0)
                     .numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        recon = np.array(_PIL.fromarray(recon_256).resize((W, H), _PIL.Resampling.LANCZOS))

        cbr_val = float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y)
        actual_channel_uses = int(cbr_val * 256 * 256 * 3)

        channel_uses = actual_channel_uses
        if self.match_rate and context:
            for _ref in self.reference_method_names:
                _tgt = context.get(_ref, {}).get('channel_use', 0)
                if _tgt > 0:
                    if _tgt > actual_channel_uses:
                        channel_uses = _tgt
                    break

        return {
            "recon":        recon,
            "channel_uses": channel_uses,
            "actual_channel_uses": actual_channel_uses,
            "cbr":          cbr_val,
            **self._ideal_fields(W, H),
        }


class NTSCCIndexAttnMethod(NTSCCIndexMethod):
    """NTSCCIndexMethod + attention-guided rate allocation + match_rate (TG-JSCC)."""

    name         = "ntscc_index_attn"
    display_name = "NTSCC (Attn+Index+Polar)"

    def __init__(self, quality=2, snr_db=10.0, channel_enabled=True,
                 match_rate=False, use_side_info=False, idx_code_rate=0.5,
                 attn_alpha=1.0, eta_override=None, snr_matched=False):
        super().__init__(quality, snr_db, channel_enabled, match_rate, use_side_info,
                         idx_code_rate=idx_code_rate, attn_alpha=attn_alpha,
                         eta_override=eta_override, snr_matched=snr_matched)

    def encode(self, img_array, attention_rollout, H, W, context=None):
        self._ensure_model()
        from PIL import Image as _PIL
        import torchvision.transforms.functional as TF

        if self._default_eta is None:
            self._default_eta = float(self._model.eta)

        pil_256 = _PIL.fromarray(img_array).resize((256, 256), _PIL.Resampling.LANCZOS)
        x = TF.to_tensor(pil_256).unsqueeze(0).to(self._device)
        self._model.also_ideal_idx = self.also_ideal
        if self.eta_search and self.match_rate and context:
            _out = self._encode_eta_search(x, attention_rollout, H, W, context)
            if _out is not None:
                return _out

        with torch.no_grad():
            _, cbr_y, x_hat = self._model.forward_attn_rate(
                x, attention_rollout, attn_alpha=self.attn_alpha
            )

        if self.match_rate and context:
            base_cu = int((float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y))
                          * 256 * 256 * 3)
            target_cu = 0
            for ref in self.reference_method_names:
                target_cu = context.get(ref, {}).get('channel_use', 0)
                if target_cu > 0:
                    break
            if target_cu > 0 and base_cu > 0:
                import math as _math
                _n_bits = 16 * 16 * 4
                _idx_cu = _math.ceil(_n_bits / self._idx_comm_system.K) * self._idx_comm_system.N // 2
                _base_y   = max(1, base_cu   - _idx_cu)
                _target_y = max(0, target_cu - _idx_cu)
                scale      = _target_y / _base_y
                target_eta = float(np.clip(self._default_eta * scale, 0.02, 2.0))
                self._model.eta = target_eta
                with torch.no_grad():
                    _, cbr_y, x_hat = self._model.forward_attn_rate(
                        x, attention_rollout, attn_alpha=self.attn_alpha
                    )
                self._model.eta = self._default_eta

        recon_256 = (x_hat[0].cpu().clamp(0.0, 1.0)
                     .numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        recon = np.array(_PIL.fromarray(recon_256).resize((W, H), _PIL.Resampling.LANCZOS))
        cbr_val = float(cbr_y.item()) if hasattr(cbr_y, 'item') else float(cbr_y)
        actual_channel_uses = int(cbr_val * 256 * 256 * 3)

        channel_uses = actual_channel_uses
        if self.match_rate and context:
            for _ref in self.reference_method_names:
                _tgt = context.get(_ref, {}).get('channel_use', 0)
                if _tgt > 0:
                    if _tgt > actual_channel_uses:
                        channel_uses = _tgt
                    break

        return {"recon": recon, "channel_uses": channel_uses, "cbr": cbr_val,
                "actual_channel_uses": actual_channel_uses, **self._ideal_fields(W, H)}
