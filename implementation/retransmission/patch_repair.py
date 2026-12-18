"""Conceals failed patches by bilinear interpolation from neighboring patches.

Input: received image, failed-patch mask.
Output: repaired image.
"""

import numpy as np


def bilinear_patch_repair(recon: np.ndarray, crc_fail_196, patch_grid: int = 14) -> np.ndarray:
    from scipy.interpolate import griddata, RegularGridInterpolator
    from implementation.source_coding.AttentionJPEGV2 import attn_patch_block_rects_14x14

    fail_2d = np.asarray(crc_fail_196, dtype=bool).reshape(patch_grid, patch_grid)
    if not fail_2d.any():
        return recon.copy()

    H, W = recon.shape[:2]
    Hp, Wp = ((H + 7) // 8) * 8, ((W + 7) // 8) * 8
    y_edges_blk, x_edges_blk, _ = attn_patch_block_rects_14x14(Hp, Wp)
    y_edges = np.clip(y_edges_blk * 8, 0, H)
    x_edges = np.clip(x_edges_blk * 8, 0, W)

    patch_mean = np.zeros((patch_grid, patch_grid, 3), dtype=np.float64)
    for r in range(patch_grid):
        for c in range(patch_grid):
            if not fail_2d[r, c]:
                cell = recon[y_edges[r]:y_edges[r + 1], x_edges[c]:x_edges[c + 1]]
                patch_mean[r, c] = cell.reshape(-1, 3).mean(axis=0)

    valid_rc = np.argwhere(~fail_2d)
    fail_rc = np.argwhere(fail_2d)
    valid_vals = patch_mean[~fail_2d]

    if len(valid_rc) < 3:
        fill = valid_vals.mean(axis=0) if len(valid_vals) else np.full(3, 128.0)
        patch_mean[fail_2d] = fill
    else:
        filled = griddata(valid_rc, valid_vals, fail_rc, method='linear')
        nan_mask = np.isnan(filled).any(axis=1)
        if nan_mask.any():
            filled[nan_mask] = griddata(valid_rc, valid_vals, fail_rc[nan_mask], method='nearest')
        patch_mean[fail_2d] = filled

    y = np.linspace(0, 1, patch_grid)
    x = np.linspace(0, 1, patch_grid)
    f = RegularGridInterpolator((y, x), patch_mean, method='linear', bounds_error=False, fill_value=None)
    y_new = (np.arange(H) + 0.5) / H
    x_new = (np.arange(W) + 0.5) / W
    Y, X = np.meshgrid(y_new, x_new, indexing='ij')
    pts = np.stack([Y.ravel(), X.ravel()], axis=-1)
    upsampled = f(pts).reshape(H, W, 3)

    fail_pixel_mask = np.zeros((H, W), dtype=bool)
    for r, c in fail_rc:
        fail_pixel_mask[y_edges[r]:y_edges[r + 1], x_edges[c]:x_edges[c + 1]] = True

    repaired = recon.astype(np.float64).copy()
    repaired[fail_pixel_mask] = upsampled[fail_pixel_mask]
    return np.clip(repaired, 0, 255).astype(np.uint8)
