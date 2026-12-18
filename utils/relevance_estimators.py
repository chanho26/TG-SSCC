"""Alternative relevance estimators for the ablation of Fig. 5(a).

Input: RGB image.
Output: relevance on the 14 x 14 token grid, in the format of the attention rollout.
"""
import os
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter
from torchvision import transforms

from utils.attention_utils import letterbox_content_box
from utils.deit_attention_extractor import LetterboxPad

_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
_TF = transforms.Compose([LetterboxPad(224), transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])
PLACES_CKPT = os.path.expanduser('~/.cache/torch/hub/checkpoints/resnet18_places365.pth.tar')


def normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64).reshape(-1)
    s = m.sum()
    return (m / s) if s > 0 else np.full(m.size, 1.0 / m.size)


def entropy(m: np.ndarray) -> float:
    """Normalized entropy (0 = concentrated on one token, 1 = uniform)."""
    p = normalize(m)
    return float(-(p * np.log(p + 1e-300)).sum() / np.log(p.size))


def apply_floor(m: np.ndarray, floor_frac: float = 0.01) -> np.ndarray:
    """Removes values <= 0, adds a floor of floor_frac times the maximum, and normalizes to sum 1."""
    m = np.clip(np.asarray(m, dtype=np.float64).reshape(-1), 0, None)
    mx = m.max()
    if mx <= 0:
        return np.full(m.size, 1.0 / m.size)
    return normalize(m + floor_frac * mx)


def match_entropy(m: np.ndarray, target_h: float, iters: int = 40) -> tuple:
    """Finds by bisection the gamma at which the normalized entropy of m^gamma equals target_h (assumes m > 0)."""
    m = normalize(m)
    if np.allclose(m, m[0]):
        return m, 1.0
    lo, hi = np.log(1e-3), np.log(50.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if entropy(m ** np.exp(mid)) > target_h:
            lo = mid
        else:
            hi = mid
    g = float(np.exp(0.5 * (lo + hi)))
    return normalize(m ** g), g


def random_permutation(rollout: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    r = np.asarray(rollout, dtype=np.float64).reshape(-1)
    return normalize(r[rng.permutation(r.size)])


class _GradCAM:
    """Computes cam = ReLU(sum_c mean(G_c) * A_c) from the target-layer output A and its gradient G."""

    def __init__(self, model, layer, device):
        self.model, self.device = model.eval().to(device), device
        self._act = None
        layer.register_forward_hook(self._hook)

    def _hook(self, _m, _i, out):
        out.retain_grad()
        self._act = out

    def _forward_backward(self, pil):
        x = _TF(pil.convert('RGB')).unsqueeze(0).to(self.device)
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            cls = int(logits[0].argmax())
            logits[0, cls].backward()
        return self._act.detach(), self._act.grad.detach(), cls


class DeiTGradCAM(_GradCAM):
    """DeiT's head uses only the CLS token, so the patch tokens of the last block output get no gradient."""

    def __init__(self, model_name='deit_tiny_patch16_224', device='cuda'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = torch.hub.load('facebookresearch/deit:main', model_name, pretrained=True)
        super().__init__(model, model.blocks[-1].norm1, device)

    def __call__(self, pil) -> np.ndarray:
        A, G, self.last_class = self._forward_backward(pil)
        A, G = A[0, 1:], G[0, 1:]
        w = G.mean(dim=0)
        return torch.relu((A * w).sum(-1)).cpu().numpy().astype(np.float64)


class PlacesGradCAM(_GradCAM):
    """ResNet-18 trained on Places365 (365 scene classes; official MIT CSAIL weights)."""

    def __init__(self, ckpt=PLACES_CKPT, device='cuda'):
        import torchvision
        model = torchvision.models.resnet18(num_classes=365)
        sd = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
        model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()})
        super().__init__(model, model.layer3, device)

    def __call__(self, pil) -> np.ndarray:
        A, G, self.last_class = self._forward_backward(pil)
        w = G[0].mean(dim=(1, 2))
        cam = torch.relu((A[0] * w[:, None, None]).sum(0))
        return cam.reshape(-1).cpu().numpy().astype(np.float64)


def spectral_residual(pil, scale: int = 64) -> np.ndarray:
    """Hou & Zhang (2007)."""
    pil = pil.convert('RGB')
    W, H = pil.size
    x0, y0, x1, y1 = letterbox_content_box(W, H, size=224)
    cw, ch = x1 - x0, y1 - y0
    s = scale / max(cw, ch)
    sw, sh = max(8, round(cw * s)), max(8, round(ch * s))
    g = np.asarray(pil.convert('L').resize((sw, sh), Image.BILINEAR), dtype=np.float64)
    Fz = np.fft.fft2(g)
    log_a = np.log(np.abs(Fz) + 1e-8)
    resid = log_a - uniform_filter(log_a, size=3, mode='nearest')
    sal = np.abs(np.fft.ifft2(np.exp(resid + 1j * np.angle(Fz)))) ** 2
    sal = gaussian_filter(sal, sigma=2.5)
    sal = np.asarray(Image.fromarray(sal.astype(np.float32)).resize((cw, ch), Image.BILINEAR), dtype=np.float64)
    canvas = np.zeros((224, 224))
    canvas[y0:y1, x0:x1] = sal
    return canvas.reshape(14, 16, 14, 16).mean(axis=(1, 3)).reshape(-1)


class NTSCCEntropy:
    """Uses the per-location information estimated by the hyperprior of a reconstruction model (NTSCC) as
    relevance."""

    def __init__(self, snr_db=3.0, device='cuda'):
        from implementation.jscc.ntscc_method import NTSCCIndexMethod
        m = NTSCCIndexMethod(quality=1, snr_db=snr_db, channel_enabled=True, match_rate=False,
                             idx_code_rate=0.45, snr_matched=True)
        m._ensure_model()
        self.net, self.dev = m._model, m._device

    @torch.no_grad()
    def __call__(self, pil) -> np.ndarray:
        import torchvision.transforms.functional as TF
        W, H = pil.size
        x = TF.to_tensor(pil.convert('RGB').resize((256, 256), Image.Resampling.LANCZOS)).unsqueeze(0).to(self.dev)
        net = self.net
        net.update_resolution(256, 256)
        _, _, _, _, y, _, _, _ = net.forward_NTC(x, require_probs=True)
        scales, means = net.hs(net.ha(y)).chunk(2, 1)
        lik = net.feature_probs_based_Gaussian(y, means, scales).clamp_min(1e-9)
        bits = (-torch.log2(lik)).sum(1, keepdim=True)
        x0, y0, x1, y1 = letterbox_content_box(W, H)
        canvas = torch.zeros(1, 1, 224, 224, device=bits.device)
        canvas[..., y0:y1, x0:x1] = F.interpolate(bits, size=(y1 - y0, x1 - x0), mode='bilinear', align_corners=False)
        self.last_total_bits = float(bits.sum())
        return F.avg_pool2d(canvas, 16).reshape(-1).cpu().numpy().astype(np.float64)


class RelevanceBank:
    """Builds only the relevance types that are needed, lazily."""

    KINDS = ('random', 'gradcam', 'places', 'sr', 'ntscc')

    def __init__(self, kinds, norm='floor', floor_frac=0.01, device='cuda'):
        self.kinds = [k for k in kinds if k in self.KINDS]
        self.norm, self.floor_frac, self.device = norm, floor_frac, device
        self._gradcam = DeiTGradCAM(device=device) if 'gradcam' in self.kinds else None
        self._places = PlacesGradCAM(device=device) if 'places' in self.kinds else None
        self._ntscc = NTSCCEntropy(device=device) if 'ntscc' in self.kinds else None

    def compute(self, pil, rollout, rng: np.random.Generator) -> dict:
        """Returns: {kind: (196,) map, '_raw': {kind: original map}, '_info': {kind: {...}}}."""
        out, raw, info = {}, {}, {}
        h_roll = entropy(rollout)
        for k in self.kinds:
            if k == 'random':
                m = random_permutation(rollout, rng)
                out[k], raw[k] = m, m
                info[k] = {'entropy': entropy(m)}
                continue
            if k == 'gradcam':
                r = self._gradcam(pil); extra = {'target_class': self._gradcam.last_class}
            elif k == 'places':
                r = self._places(pil); extra = {'target_class': self._places.last_class}
            elif k == 'ntscc':
                r = self._ntscc(pil); extra = {'ntscc_total_bits': self._ntscc.last_total_bits}
            else:
                r = spectral_residual(pil); extra = {}
            raw[k] = r
            m = apply_floor(r, self.floor_frac)
            extra['entropy_floor'] = entropy(m)
            if self.norm == 'entropy':
                m, gamma = match_entropy(m, h_roll)
                extra['gamma'] = gamma
            out[k] = m
            info[k] = {**extra, 'entropy': entropy(m)}
        out['_raw'], out['_info'] = raw, info
        return out
