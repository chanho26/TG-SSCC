"""Plots of attention and quality maps.

Input: image and attention or quality map.
Output: matplotlib figures.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import os
import argparse

from utils.deit_attention_extractor import AttentionExtractor
from utils.attention_utils import (
    process_attention_mean,
    process_attention_rollout,
    interpolate_attention_14x14,
)


def show_attention_rollout_overlay(
    pil_img,
    attention_rollout,
    patch_grid=14,
    alpha=0.45,
    show_grid=True,
    show_values=False,
    value_fmt="{:.4f}",
    text_fontsize=6,
    save_path=None,
    dpi=200,
    show_colorbar=False,
):
    """Overlay attention rollout heatmap on image (single panel)."""
    att_2d = np.asarray(attention_rollout, dtype=np.float32).reshape(patch_grid, patch_grid)
    vmin, vmax = float(att_2d.min()), float(att_2d.max())

    W, H = pil_img.size
    att_up = interpolate_attention_14x14(attention_rollout, H, W, W, H, use_interp=True).astype(np.float32)

    plt.figure(figsize=(6, 6))
    plt.imshow(pil_img)
    im = plt.imshow(att_up, cmap="jet", alpha=alpha, vmin=vmin, vmax=vmax)
    plt.axis("off")
    plt.title("Attention Rollout (overlay)")
    if show_colorbar:
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
        cbar.set_label("Attention rollout score")

    if show_grid or show_values:
        cell_w = W / patch_grid
        cell_h = H / patch_grid

        if show_grid:
            for i in range(1, patch_grid):
                plt.plot([i * cell_w, i * cell_w], [0, H], "w-", linewidth=1, alpha=0.35)
                plt.plot([0, W], [i * cell_h, i * cell_h], "w-", linewidth=1, alpha=0.35)

        if show_values:
            for r in range(patch_grid):
                for c in range(patch_grid):
                    plt.text(
                        (c + 0.5) * cell_w,
                        (r + 0.5) * cell_h,
                        value_fmt.format(float(att_2d[r, c])),
                        ha="center", va="center",
                        fontsize=text_fontsize, color="white",
                    )

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.show()

    if show_values:
        plt.figure(figsize=(6, 6))
        plt.imshow(att_2d, interpolation="nearest")
        plt.title("Attention Rollout Values (14x14)")
        plt.axis("off")
        for r in range(patch_grid):
            for c in range(patch_grid):
                plt.text(c, r, value_fmt.format(float(att_2d[r, c])),
                         ha="center", va="center", fontsize=7, color="white")
        if save_path:
            root, ext = os.path.splitext(save_path)
            plt.savefig(root + "_values" + ext, dpi=dpi, bbox_inches="tight")
        plt.show()

    return att_up, att_2d


def show_block_quality_overlay(
    pil_img,
    quality_map_flat,
    *,
    block_size=8,
    alpha=0.45,
    show_colorbar=True,
    show_grid=True,
    show_values=False,
    value_fmt="{:d}",
    text_fontsize=6,
    save_path=None,
    dpi=200,
):
    """Overlay per-8×8-block JPEG quality map on image (single panel)."""
    if not isinstance(pil_img, Image.Image):
        raise TypeError("pil_img must be a PIL.Image")

    W, H = pil_img.size
    assert H % block_size == 0 and W % block_size == 0

    nb_h = H // block_size
    nb_w = W // block_size
    q = np.asarray(quality_map_flat, dtype=np.int32).reshape(nb_h, nb_w)

    q_vis = np.clip((q.astype(np.float32) - 1.0) / 99.0, 0.0, 1.0)
    q_img = Image.fromarray((q_vis * 255).astype(np.uint8), mode="L")
    q_img = q_img.resize((W, H), resample=Image.NEAREST)

    q_up = np.repeat(np.repeat(q, block_size, axis=0), block_size, axis=1)
    q_min, q_max = int(np.min(q)), int(np.max(q))
    if q_min == q_max:
        q_min, q_max = max(q_min - 1, 1), min(q_max + 1, 100)

    plt.figure(figsize=(6, 6))
    plt.imshow(pil_img)
    im = plt.imshow(q_up, cmap="viridis", alpha=alpha, interpolation="nearest",
                    extent=[0, W, H, 0], vmin=q_min, vmax=q_max)

    if show_colorbar:
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
        cbar.set_label(f"JPEG Quality (scaled: {q_min}-{q_max})")

    plt.axis("off")
    plt.title("Per-8x8 JPEG Quality Map (overlay)")

    if show_grid or show_values:
        cell_w = W / nb_w
        cell_h = H / nb_h

        if show_grid:
            for i in range(1, nb_w):
                plt.plot([i * cell_w, i * cell_w], [0, H], "w-", linewidth=0.8, alpha=0.25)
            for i in range(1, nb_h):
                plt.plot([0, W], [i * cell_h, i * cell_h], "w-", linewidth=0.8, alpha=0.25)

        if show_values:
            for r in range(nb_h):
                for c in range(nb_w):
                    plt.text(
                        (c + 0.5) * cell_w, (r + 0.5) * cell_h,
                        value_fmt.format(int(q[r, c])),
                        ha="center", va="center",
                        fontsize=text_fontsize, color="white",
                    )

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.show()

    return q_img, q


def show_v3_patch_quality_overlay(
    pil_img,
    keep_mask,
    patch_q,
    *,
    patch_grid: int = 14,
    alpha: float = 0.55,
    show_values: bool = True,
    text_fontsize: int = 5,
    save_path=None,
    dpi: int = 200,
):
    """Overlays V3 keep/degrade patches on the image in different colors."""
    W, H = pil_img.size
    keep_mask  = np.asarray(keep_mask,  dtype=bool).reshape(patch_grid, patch_grid)
    patch_q    = np.asarray(patch_q,    dtype=np.float32).reshape(patch_grid, patch_grid)

    q_norm = np.clip(patch_q / 100.0, 0.0, 1.0)

    overlay = np.zeros((patch_grid, patch_grid, 3), dtype=np.float32)
    overlay[keep_mask,  1] = 0.4 + 0.6 * q_norm[keep_mask]
    overlay[~keep_mask, 0] = 0.4 + 0.6 * q_norm[~keep_mask]

    overlay_img = Image.fromarray((overlay * 255).astype(np.uint8)).resize((W, H), Image.NEAREST)
    overlay_arr = np.asarray(overlay_img, dtype=np.float32) / 255.0

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(pil_img)
    ax.imshow(overlay_arr, alpha=alpha)

    cell_w = W / patch_grid
    cell_h = H / patch_grid

    for i in range(1, patch_grid):
        ax.plot([i * cell_w, i * cell_w], [0, H], "w-", linewidth=0.8, alpha=0.4)
        ax.plot([0, W], [i * cell_h, i * cell_h], "w-", linewidth=0.8, alpha=0.4)

    if show_values:
        for r in range(patch_grid):
            for c in range(patch_grid):
                label = f"K{int(patch_q[r,c])}" if keep_mask[r,c] else f"D{int(patch_q[r,c])}"
                ax.text(
                    (c + 0.5) * cell_w, (r + 0.5) * cell_h,
                    label, ha="center", va="center",
                    fontsize=text_fontsize, color="white",
                    fontweight="bold",
                )

    ax.set_title(f"V3 Patch Quality Map  (green=keep, red=degrade)")
    ax.axis("off")

    import matplotlib.patches as mpatches
    legend = [
        mpatches.Patch(color=(0, 0.7, 0), label="Keep (high R)"),
        mpatches.Patch(color=(0.8, 0, 0), label="Degrade (low R)"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=8, framealpha=0.7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  → saved: {save_path}")
    plt.close(fig)

    return overlay_arr


def show_v3_block_quality_overlay(
    pil_img,
    keep_mask,
    keep_block_q,
    patch_q,
    H: int,
    W: int,
    *,
    alpha: float = 0.6,
    show_colorbar: bool = True,
    save_path=None,
    dpi: int = 200,
):
    """Overlays the block-level effective quality map of V3 on the image."""
    from implementation.source_coding.AttentionJPEGV2 import attn_patch_block_rects_14x14

    Hp = ((H + 7) // 8) * 8
    Wp = ((W + 7) // 8) * 8
    Bh, Bw = Hp // 8, Wp // 8
    _, _, rects = attn_patch_block_rects_14x14(Hp, Wp)

    keep_mask = np.asarray(keep_mask, dtype=bool)
    patch_q   = np.asarray(patch_q,   dtype=np.int32)

    q_map    = np.zeros((Bh, Bw), dtype=np.int32)
    deg_mask = np.zeros((Bh, Bw), dtype=bool)

    for p in range(196):
        by0, by1, bx0, bx1 = [int(x) for x in rects[p].tolist()]
        if keep_mask[p] and p in keep_block_q:
            ph, pw = by1 - by0, bx1 - bx0
            q_map[by0:by1, bx0:bx1] = keep_block_q[p].reshape(ph, pw).astype(np.int32)
        else:
            q_map[by0:by1, bx0:bx1] = int(patch_q[p])
            deg_mask[by0:by1, bx0:bx1] = True

    W_img, H_img = pil_img.size
    q_up  = np.repeat(np.repeat(q_map,   8, axis=0), 8, axis=1)[:H_img, :W_img]
    dg_up = np.repeat(np.repeat(deg_mask, 8, axis=0), 8, axis=1)[:H_img, :W_img]

    q_min = int(q_map[~deg_mask].min()) if (~deg_mask).any() else 1
    q_max = int(q_map[~deg_mask].max()) if (~deg_mask).any() else 100

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(pil_img)
    im = ax.imshow(q_up, cmap="viridis", alpha=alpha, interpolation="nearest",
                   extent=[0, W_img, H_img, 0], vmin=q_min, vmax=q_max)

    hatch_arr = np.zeros((*dg_up.shape, 4), dtype=np.float32)
    hatch_arr[dg_up] = [0.8, 0.2, 0.0, 0.35]
    ax.imshow(hatch_arr, interpolation="nearest", extent=[0, W_img, H_img, 0])

    if show_colorbar:
        cbar = plt.colorbar(im, fraction=0.046, pad=0.04, ax=ax)
        cbar.set_label(f"Keep block Q ({q_min}–{q_max})")

    ax.set_title("V3 Block Quality Map  (orange=degrade patch area)")
    ax.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"  → saved: {save_path}")
    plt.close(fig)

    return q_map


def visualize_attention_heatmap(cls_attention, original_image, layer_idx,
                                output_dir, mode_suffix=''):
    """Save a standalone attention heatmap (no image background)."""
    patch_size = int(len(cls_attention) ** 0.5)
    attention_map = cls_attention.reshape(patch_size, patch_size)

    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    fig.suptitle(f'Attention Map - Layer {layer_idx} (Head-Averaged{mode_suffix})', fontsize=16)
    im = ax.imshow(attention_map, cmap='viridis', interpolation='nearest')
    ax.set_title('CLS Token → Patches', fontsize=12)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    suffix = mode_suffix.replace(' ', '_').replace('-', '_')
    output_path = os.path.join(output_dir, f'layer_{layer_idx}_heatmap{suffix}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def visualize_attention_overlay(cls_attention, original_image, layer_idx,
                                output_dir, mode_suffix=''):
    """Save a 3-panel figure: original | attention map | overlay."""
    patch_size = int(len(cls_attention) ** 0.5)
    attention_map = cls_attention.reshape(patch_size, patch_size)

    attention_resized = np.array(
        Image.fromarray(attention_map).resize(original_image.size, Image.BILINEAR)
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    im = axes[1].imshow(attention_resized, cmap='jet')
    axes[1].set_title(f'Attention Map\nLayer {layer_idx}')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(original_image)
    axes[2].imshow(attention_resized, cmap='jet', alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    suffix = mode_suffix.replace(' ', '_').replace('-', '_')
    output_path = os.path.join(output_dir, f'layer_{layer_idx}_overlay{suffix}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def visualize_all_layers_grid(attention_maps, original_image, output_dir, mode_suffix=''):
    """Save a grid of all-layer attention overlays."""
    num_layers = len([k for k in attention_maps if attention_maps[k] is not None])
    if num_layers == 0:
        print("Warning: No attention data available")
        return

    cols = 4
    rows = (num_layers + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    fig.suptitle(f'Attention Maps - All Layers{mode_suffix}', fontsize=16)

    for layer_idx in range(num_layers):
        layer_name = f'block_{layer_idx}'
        if layer_name not in attention_maps or attention_maps[layer_name] is None:
            continue
        row, col = layer_idx // cols, layer_idx % cols
        ax = axes[row, col]
        cls_attention = attention_maps[layer_name]
        patch_size = int(len(cls_attention) ** 0.5)
        attention_map = cls_attention.reshape(patch_size, patch_size)
        attention_resized = np.array(
            Image.fromarray(attention_map).resize(original_image.size, Image.BILINEAR)
        )
        ax.imshow(original_image, alpha=0.5)
        ax.imshow(attention_resized, cmap='jet', alpha=0.5)
        ax.set_title(f'Layer {layer_idx}', fontsize=10)
        ax.axis('off')

    for idx in range(num_layers, rows * cols):
        axes[idx // cols, idx % cols].axis('off')

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    suffix = mode_suffix.replace(' ', '_').replace('-', '_')
    output_path = os.path.join(output_dir, f'all_layers{suffix}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize DeiT Attention Maps')
    parser.add_argument('--image_path', type=str,
                        default='val_sample/n01440764/ILSVRC2012_val_00000293.JPEG')
    parser.add_argument('--output-dir', type=str, default='outputs/attention_maps')
    parser.add_argument('--layer', type=int, default=None)
    parser.add_argument('--mode', type=str, default='both',
                        choices=['mean', 'rollout', 'both'])
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        return

    print(f"Processing image: {args.image_path}")
    extractor = AttentionExtractor(model_name='deit_tiny_patch16_224')
    image = Image.open(args.image_path).convert("RGB")
    predictions, raw_attention_maps, original_image = extractor.classify(image, top_k=5)

    print("\nTop Predictions:")
    for i, (idx, name, prob) in enumerate(predictions, 1):
        print(f"{i}. {name} ({prob*100:.2f}%)")

    modes = []
    if args.mode in ['mean', 'both']:
        modes.append(('mean', ' - Mean'))
    if args.mode in ['rollout', 'both']:
        modes.append(('rollout', ' - Rollout'))

    for mode, suffix in modes:
        print(f"\n{'='*60}\nProcessing with {mode.upper()} attention...\n{'='*60}")

        processed_maps = (process_attention_mean(raw_attention_maps)
                          if mode == 'mean'
                          else process_attention_rollout(raw_attention_maps))

        if mode == 'rollout':
            cls_attn = processed_maps['block_0']
            visualize_attention_heatmap(cls_attn, original_image, 0, args.output_dir, suffix)
            visualize_attention_overlay(cls_attn, original_image, 0, args.output_dir, suffix)
        else:
            if args.layer is not None:
                layer_name = f'block_{args.layer}'
                if layer_name in processed_maps and processed_maps[layer_name] is not None:
                    cls_attn = processed_maps[layer_name]
                    visualize_attention_heatmap(cls_attn, original_image, args.layer,
                                               args.output_dir, suffix)
                    visualize_attention_overlay(cls_attn, original_image, args.layer,
                                               args.output_dir, suffix)
            else:
                visualize_all_layers_grid(processed_maps, original_image, args.output_dir, suffix)
                for layer_idx in range(extractor.get_num_layers()):
                    layer_name = f'block_{layer_idx}'
                    if layer_name in processed_maps and processed_maps[layer_name] is not None:
                        cls_attn = processed_maps[layer_name]
                        visualize_attention_heatmap(cls_attn, original_image, layer_idx,
                                                   args.output_dir, suffix)
                        visualize_attention_overlay(cls_attn, original_image, layer_idx,
                                                   args.output_dir, suffix)

    print(f"\n{'='*60}\nAll visualizations saved to: {args.output_dir}\n{'='*60}")


if __name__ == "__main__":
    main()
