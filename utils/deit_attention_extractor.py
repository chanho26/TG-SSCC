"""DeiT-Tiny classifier that also returns the attention rollout.

Input: RGB image.
Output: class prediction and attention rollout.
"""

import warnings
import torch
from torchvision import transforms
from PIL import Image
from collections import defaultdict
import json
import os

from typing import Optional

from utils.attention_utils import letterbox_content_box

def maybe_add_mask(scores: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
    return scores if attn_mask is None else scores + attn_mask


class LetterboxPad:
    """Resizes the long side to `size` while keeping the aspect ratio and pads the short side with the ImageNet
    mean color to a square."""
    def __init__(self, size: int = 224, fill=(124, 117, 104)):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        W, H = img.size
        x0, y0, x1, y1 = letterbox_content_box(W, H, size=self.size)
        img = img.resize((x1 - x0, y1 - y0), Image.BILINEAR)
        canvas = Image.new('RGB', (self.size, self.size), self.fill)
        canvas.paste(img, (x0, y0))
        return canvas

class AttentionExtractor:
    """Extract attention scores from DeiT model"""

    def __init__(self, model_name='deit_tiny_patch16_224'):
        """Initialize DeiT model and setup attention extraction"""
        print(f"Loading {model_name} model...")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
            warnings.filterwarnings("ignore", message="Overwriting.*in registry")
            self.model = torch.hub.load('facebookresearch/deit:main', model_name, pretrained=True)
        self.model.eval()

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        print(f"Model loaded on {self.device}")

        self.attention_scores = defaultdict(list)

        self._register_hooks()

        self.transform = transforms.Compose([
            LetterboxPad(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225]),
        ])

        self.class_names = self._load_imagenet_classes()

    def _register_hooks(self):
        """Register forward hooks to capture attention scores"""

        for i, block in enumerate(self.model.blocks):
            attn_module = block.attn

            def make_hooked_forward(module, idx):
                def hooked_forward(x, attn_mask=None, **kwargs):
                    B, N, C = x.shape
                    qkv = module.qkv(x).reshape(B, N, 3, module.num_heads,
                                                 module.head_dim).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                    q = q * module.scale


                    attn = q @ k.transpose(-2, -1)
                    attn = maybe_add_mask(attn, attn_mask)
                    attn = attn.softmax(dim=-1)
                    if module.training:
                        attn = module.attn_drop(attn)

                    self.attention_scores[f'block_{idx}'].append(attn.detach().cpu())


                    x = attn @ v                    
                    x = x.transpose(1, 2).reshape(B, N, C)
                    x = module.norm(x)
                    x = module.proj(x)
                    x = module.proj_drop(x)
                    return x
                return hooked_forward                

            attn_module.forward = make_hooked_forward(attn_module, i)

    def clear_attention_scores(self):
        """Clear stored attention scores"""
        self.attention_scores = defaultdict(list)

    def preprocess_image(self, image):
        """Preprocess image"""

        if not isinstance(image, Image.Image):
            raise ValueError("Input must be a PIL Image object")
        image_rgb = image.convert('RGB')
        return self.transform(image_rgb).unsqueeze(0), image_rgb

    def classify(self, image, top_k=5):
        """Classify image and extract attention scores"""

        self.clear_attention_scores()

        image_tensor, original_image = self.preprocess_image(image)
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(image_tensor)

        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_probs, top_indices = torch.topk(probabilities, top_k)

        predictions = [
            (idx.item(), self.class_names.get(idx.item(), f"Class {idx.item()}"), prob.item())
            for idx, prob in zip(top_indices, top_probs)
        ]

        attention_maps = {
            layer: torch.stack(scores)[0].numpy() if scores else None
            for layer, scores in self.attention_scores.items()
        }

        return predictions, attention_maps, original_image

    def _load_imagenet_classes(self):
        """Load ImageNet class names"""
        try:
            import urllib.request
            url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
            with urllib.request.urlopen(url) as f:
                classes = [line.strip().decode('utf-8') for line in f.readlines()]
            return {i: name for i, name in enumerate(classes)}
        except:
            print("Warning: Could not load ImageNet class names, using indices")
            return {}

    def get_num_layers(self):
        """Get number of transformer layers"""
        return len(self.model.blocks)

    def get_num_heads(self):
        """Get number of attention heads per layer"""
        return self.model.blocks[0].attn.num_heads

    def get_num_patches(self):
        """Get number of patches (including class token)"""
        return self.model.patch_embed.num_patches + 1


def save_predictions(predictions, output_path):
    """Save predictions to JSON file"""
    results = [
        {
            'rank': i + 1,
            'class_idx': pred[0],
            'class_name': pred[1],
            'probability': f"{pred[2]:.4f}"
        }
        for i, pred in enumerate(predictions)
    ]

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nTop predictions saved to {output_path}")


def print_predictions(predictions):
    """Print predictions in a formatted way"""
    print("\n" + "="*60)
    print("Top Predictions:")
    print("="*60)
    for i, (idx, name, prob) in enumerate(predictions, 1):
        print(f"{i}. {name} (Class {idx})")
        print(f"   Probability: {prob:.4f} ({prob*100:.2f}%)")
    print("="*60)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python deit_attention_extractor.py <image_path>")
        print("\nExample: python deit_attention_extractor.py sample.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)

    extractor = AttentionExtractor(model_name='deit_tiny_patch16_224')

    print(f"\nProcessing image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    predictions, attention_maps, original_image = extractor.classify(image, top_k=5)

    print_predictions(predictions)

    os.makedirs('outputs/predictions', exist_ok=True)
    pred_output = 'outputs/predictions/predictions.json'
    save_predictions(predictions, pred_output)

    print(f"\nAttention Information:")
    print(f"  - Number of layers: {extractor.get_num_layers()}")
    print(f"  - Number of heads per layer: {extractor.get_num_heads()}")
    print(f"  - Number of patches: {extractor.get_num_patches()}")

    for layer_name, attn in attention_maps.items():
        if attn is not None and len(attn) > 0:
            print(f"  - {layer_name}: shape {attn[0].shape}")

    print("\nAttention scores extracted successfully!")
    print("Use visualize_attention.py to create attention map visualizations.")
