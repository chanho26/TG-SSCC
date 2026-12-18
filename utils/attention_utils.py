"""Processing of the DeiT attention rollout into relevance maps.

Input: attention rollout of the 14 x 14 token grid.
Output: normalized relevance and its interpolation to the image grid.
"""

import torch
import numpy as np
from scipy.interpolate import RegularGridInterpolator


@torch.no_grad()
def compute_rollout_attention(all_layer_matrices, start_layer=0):
    """Compute attention rollout across layers."""
    num_tokens = all_layer_matrices.shape[-1]
    identity = torch.eye(num_tokens, device=all_layer_matrices.device)
    identity = identity.repeat(*all_layer_matrices.shape[:-2], 1, 1)
    all_layer_matrices = all_layer_matrices + identity

    joint_attention = all_layer_matrices[start_layer]
    for i in range(start_layer + 1, len(all_layer_matrices)):
        joint_attention = torch.matmul(all_layer_matrices[i], joint_attention)

    return joint_attention


def process_attention_mean(attention_maps):
    """Process attention using mean across heads."""
    processed_maps = {}
    for layer_name, attn in attention_maps.items():
        if attn is None or len(attn) == 0:
            processed_maps[layer_name] = None
            continue
        attn_tensor = torch.from_numpy(attn[0])
        cls_attn = attn_tensor.mean(dim=0)[0, 1:]
        cls_attn = cls_attn / (cls_attn.sum() + 1e-8)
        processed_maps[layer_name] = cls_attn.numpy()
    return processed_maps


def process_attention_rollout(attention_maps):
    """Process attention using rollout across all layers."""
    attn_stack = []
    for layer_name, attn in attention_maps.items():
        if attn is None or len(attn) == 0:
            continue
        attn_stack.append(torch.from_numpy(attn))

    if len(attn_stack) == 0:
        return {'block_0': None}

    attn_stack = torch.stack(attn_stack, dim=0)
    attn_rollout = compute_rollout_attention(attn_stack)
    attn_rollout = attn_rollout.mean(dim=1)[:, 0, 1:]

    attn_rollout = attn_rollout / (attn_rollout.sum() + 1e-8)
    return {'block_0': attn_rollout[0].numpy()}


def letterbox_content_box(W: int, H: int, size: int = 224) -> tuple:
    """Returns the pixel rectangle (x0, y0, x1, y1) occupied by the image content inside the `size` x `size`
    canvas, with exactly the computation of the letterbox transform of `AttentionExtractor` (resize so that
    the long side equals `size`, then center)."""
    scale = size / max(W, H)
    new_w, new_h = max(1, round(W * scale)), max(1, round(H * scale))
    x0 = (size - new_w) // 2
    y0 = (size - new_h) // 2
    return x0, y0, x0 + new_w, y0 + new_h


def interpolate_attention_14x14(attn_14x14, out_H: int, out_W: int, native_W: int, native_H: int,
                                 *, use_interp: bool = True, letterbox_size: int = 224) -> np.ndarray:
    """Converts the 14x14 DeiT attention rollout into a dense (out_H, out_W) map of any size, so that the JPEG
    block grid (implementation/source_coding/AttentionJPEGV3.py._interpolate_block_attention) and the image
    pixel grid (utils/visualize_attention.py.show_attention_rollout_overlay) use one function and the mapping
    of the 14x14 grid is computed the same way everywhere."""
    attn = np.asarray(attn_14x14, dtype=np.float64).reshape(14, 14)
    x0, y0, x1, y1 = letterbox_content_box(native_W, native_H, size=letterbox_size)
    y_lo, y_hi = y0 / letterbox_size, y1 / letterbox_size
    x_lo, x_hi = x0 / letterbox_size, x1 / letterbox_size

    if use_interp:
        x = np.arange(14) / 13.0
        y = np.arange(14) / 13.0
        f = RegularGridInterpolator((y, x), attn, method="linear",
                                    bounds_error=False, fill_value=None)
        y_pts = np.linspace(y_lo, y_hi, out_H)
        x_pts = np.linspace(x_lo, x_hi, out_W)
        Y, X = np.meshgrid(y_pts, x_pts, indexing="ij")
        dense = f(np.stack([Y.ravel(), X.ravel()], axis=-1)).reshape(out_H, out_W)
    else:
        y_idx = np.clip(np.round(np.linspace(y_lo, y_hi, out_H) * 13).astype(np.int64), 0, 13)
        x_idx = np.clip(np.round(np.linspace(x_lo, x_hi, out_W) * 13).astype(np.int64), 0, 13)
        dense = attn[np.ix_(y_idx, x_idx)]
    return np.maximum(dense, 0.0)
