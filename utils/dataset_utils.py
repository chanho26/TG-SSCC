"""Dataset helpers: image listing and ImageNet labels.

Input: image folder or list.
Output: image paths and labels.
"""

import json
import os

import numpy as np


def load_image_paths_from_dir(directory, extensions=('.jpg', '.jpeg', '.png', '.JPEG')):
    if os.path.isfile(directory):
        return [directory] if directory.lower().endswith(extensions) else []
    image_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return sorted(image_paths)


def load_labels_from_metadata(metadata_path):
    if not os.path.exists(metadata_path):
        return None
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    raw = metadata.get('image_to_label', {})
    return {os.path.abspath(k): v for k, v in raw.items()}


def _filter_size_outliers(image_paths, true_labels, sigma=2.0):
    """Removes images whose pixel count is outside +-sigma standard deviations."""
    from PIL import Image as _PIL
    sizes = []
    for p in image_paths:
        with _PIL.open(p) as im:
            W, H = im.size
        sizes.append(W * H)
    sizes = np.array(sizes, dtype=float)
    mean, std = sizes.mean(), sizes.std()
    lo, hi = mean - sigma * std, mean + sigma * std
    keep_idx = [i for i, s in enumerate(sizes) if lo <= s <= hi]
    skipped = len(image_paths) - len(keep_idx)
    if skipped:
        print(f"[size filter] excluded {skipped} images (+-{sigma} sigma, mean {mean/1e3:.0f} Kpx, "
              f"range {lo/1e3:.0f}-{hi/1e3:.0f} Kpx)")
    filtered_paths = [image_paths[i] for i in keep_idx]
    filtered_labels = [true_labels[i] for i in keep_idx] if true_labels else None
    return filtered_paths, filtered_labels
