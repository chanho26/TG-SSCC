"""Image loading and preprocessing.

Input: image path.
Output: preprocessed image.
"""
from PIL import Image
import numpy as np
from implementation.source_coding.MyJPEG import jpeg_encode as myjpeg_encode


def preprocess_image(image):
    """Convert PIL/numpy image to RGB PIL, resized to nearest 8-multiple dimensions."""
    if isinstance(image, np.ndarray):
        image_PIL = Image.fromarray(image)
    elif isinstance(image, Image.Image):
        image_PIL = image
    else:
        raise ValueError("Input must be a PIL Image or numpy array")

    if image_PIL.mode in ('RGBA', 'LA', 'P'):
        rgb_img = Image.new('RGB', image_PIL.size, (255, 255, 255))
        rgb_img.paste(image_PIL, mask=image_PIL.split()[-1] if image_PIL.mode == 'RGBA' else None)
        image_PIL = rgb_img

    W, H = image_PIL.size
    image_PIL = image_PIL.resize(((W + 7) // 8 * 8, (H + 7) // 8 * 8), resample=Image.Resampling.BILINEAR)
    return image_PIL


def load_and_preprocess(image_path: str) -> Image.Image:
    """Loads an image file, crops it to multiples of 8, and ensures the minimum size (112 px) of the V2 patch
    grid."""
    pil = preprocess_image(Image.open(image_path).convert('RGB'))
    W, H = pil.size
    min_px = 14 * 8
    if W < min_px or H < min_px:
        new_W = ((max(W, min_px) + 7) // 8) * 8
        new_H = ((max(H, min_px) + 7) // 8) * 8
        pil = pil.resize((new_W, new_H), Image.Resampling.BILINEAR)
    return pil


def find_uniform_quality_for_target_bits(image, target_bits, tolerance=0.01, max_iterations=7):
    """Find uniform JPEG quality matching target bit budget via binary search."""
    rgb_u8 = np.array(preprocess_image(image), dtype=np.uint8)

    if target_bits <= 0:
        payload = myjpeg_encode(rgb_u8, quality=50, subsampling="444")
        return 50, 0, payload

    low_quality, high_quality = 1, 100
    best_quality, best_bits, best_payload = 50, 0, None
    best_error = float('inf')

    for _ in range(max_iterations):
        mid_quality = (low_quality + high_quality) // 2
        payload = myjpeg_encode(rgb_u8, quality=mid_quality, subsampling="444")
        current_bits = sum(s["bits"] for s in payload["streams"].values())

        error = abs(current_bits - target_bits) / target_bits
        if error < best_error:
            best_error = error
            best_quality = mid_quality
            best_bits = current_bits
            best_payload = payload

        if error <= tolerance:
            return best_quality, best_bits, best_payload

        if current_bits < target_bits:
            low_quality = mid_quality + 1
        else:
            high_quality = mid_quality - 1

        if low_quality > high_quality:
            break

    return best_quality, best_bits, best_payload
