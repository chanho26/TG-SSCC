"""YOLOS-Tiny detector that also returns the token relevance.

Input: RGB image.
Output: COCO-format detections and the token relevance used by the codec.
"""
import numpy as np
import torch
from PIL import Image
from scipy.interpolate import RegularGridInterpolator

MODEL_ID = 'hustvl/yolos-tiny'
PATCH = 16


class GridRelevance(np.ndarray):
    """gh x gw relevance with the YOLOS input size (inp_hw) and the size of the image it was taken from (src_hw)."""

    def __new__(cls, arr, inp_hw, src_hw):
        obj = np.asarray(arr, dtype=np.float64).view(cls)
        obj.inp_hw = tuple(inp_hw)
        obj.src_hw = tuple(src_hw)
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.inp_hw = getattr(obj, 'inp_hw', None)
        self.src_hw = getattr(obj, 'src_hw', None)


def block_attn_from_grid(rel, Bh, Bw, H, W, use_interp=True):
    """GridRelevance (gh, gw) -> (Bh, Bw) block weights (>= 0), bilinear at the block centers."""
    g = np.asarray(rel, dtype=np.float64)
    gh, gw = g.shape
    hin, win = rel.inp_hw
    sy, sx = hin / H, win / W
    yc = ((np.arange(Bh) + 0.5) * 8) * sy / PATCH - 0.5
    xc = ((np.arange(Bw) + 0.5) * 8) * sx / PATCH - 0.5
    yc = np.clip(yc, 0, gh - 1)
    xc = np.clip(xc, 0, gw - 1)
    if use_interp and gh > 1 and gw > 1:
        f = RegularGridInterpolator((np.arange(gh), np.arange(gw)), g, method='linear')
        Y, X = np.meshgrid(yc, xc, indexing='ij')
        out = f(np.stack([Y.ravel(), X.ravel()], -1)).reshape(Bh, Bw)
    else:
        out = g[np.ix_(np.round(yc).astype(int), np.round(xc).astype(int))]
    return np.maximum(out, 0.0)


class YolosDetector:
    def __init__(self, device='cuda'):
        from transformers import YolosForObjectDetection, YolosImageProcessor
        self.device = device
        self.proc = YolosImageProcessor.from_pretrained(MODEL_ID)
        self.model = YolosForObjectDetection.from_pretrained(MODEL_ID, attn_implementation='eager').to(device).eval()

    @torch.no_grad()
    def __call__(self, img_u8, orig_hw, relevance=False):
        """img_u8: image to process (H, W, 3)."""
        pv = self.proc(images=Image.fromarray(img_u8), return_tensors='pt')['pixel_values']
        out = self.model(pixel_values=pv.to(self.device), output_attentions=relevance)
        prob = out.logits.softmax(-1)[0]
        conf, lab = prob[:, :-1].max(-1)
        box = out.pred_boxes[0].clone()
        hin, win = pv.shape[-2:]
        oh, ow = orig_hw
        cx, cy, w, h = box.unbind(-1)
        xywh = torch.stack([(cx - w / 2) * ow, (cy - h / 2) * oh, w * ow, h * oh], -1)
        dets = np.concatenate([xywh.cpu().numpy(), conf.cpu().numpy()[:, None], lab.cpu().numpy()[:, None]], 1)
        if not relevance:
            return dets, None
        gh, gw = hin // PATCH, win // PATCH
        n_p = gh * gw
        A = torch.stack([a[0] for a in out.attentions])
        T = A.shape[-1]
        assert T == 1 + n_p + 100, (T, gh, gw)
        eye = torch.eye(T, device=A.device)
        det = slice(1 + n_p, T)
        R = (A[-1] + eye)[:, det, :]
        for l in range(A.shape[0] - 2, -1, -1):
            R = R @ (A[l] + eye)
        R = R.mean(0)[:, 1:1 + n_p]
        s = (conf[:, None] * R).sum(0)
        s = s / (s.sum() + 1e-12)
        g = s.reshape(gh, gw).cpu().numpy()
        return dets, GridRelevance(g, (hin, win), img_u8.shape[:2])
