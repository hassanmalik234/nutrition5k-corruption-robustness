"""
Standardized 19-condition synthetic image corruption benchmark across 6 families.

Extracted from `nutrition_robustness_research (1).ipynb` (Cells 38-40, 94-96).
"""

from io import BytesIO
from typing import List, Tuple
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


CORRUPTION_BENCHMARK: List[Tuple[str, str, float]] = [
    ("Gaussian Blur Mild", "blur", 1.0),
    ("Gaussian Blur Moderate", "blur", 3.0),
    ("Gaussian Blur Severe", "blur", 5.0),
    ("Gaussian Noise Mild", "noise", 0.04),
    ("Gaussian Noise Moderate", "noise", 0.12),
    ("Gaussian Noise Severe", "noise", 0.20),
    ("Brightness 0.50", "brightness", 0.50),
    ("Brightness 0.75", "brightness", 0.75),
    ("Brightness 1.25", "brightness", 1.25),
    ("Brightness 1.50", "brightness", 1.50),
    ("Contrast 0.75", "contrast", 0.75),
    ("Contrast 0.50", "contrast", 0.50),
    ("Contrast 0.25", "contrast", 0.25),
    ("JPEG Q75", "jpeg", 75),
    ("JPEG Q40", "jpeg", 40),
    ("JPEG Q10", "jpeg", 10),
    ("Resolution 112", "resolution", 112),
    ("Resolution 56", "resolution", 56),
    ("Resolution 28", "resolution", 28),
]


def get_corruption_family(condition_name: str) -> str:
    """Map an individual condition name to its parent corruption family."""
    for prefix in ("Gaussian Blur", "Gaussian Noise", "Brightness", "Contrast", "JPEG", "Resolution"):
        if condition_name.startswith(prefix):
            return prefix
    return "Clean" if condition_name == "Clean" else "Unknown"


def apply_corruption(image: Image.Image, kind: str, value: float, seed: int = 42) -> Image.Image:
    """Apply a single deterministic test-time corruption to a 224x224 RGB PIL image."""
    img = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=float(value)))
    if kind == "noise":
        arr = np.asarray(img, dtype=np.float32) / 255.0
        rng = np.random.default_rng(seed)
        corrupted = np.clip(arr + rng.normal(0.0, float(value), arr.shape), 0.0, 1.0)
        return Image.fromarray((corrupted * 255.0).astype(np.uint8))
    if kind == "brightness":
        return ImageEnhance.Brightness(img).enhance(float(value))
    if kind == "contrast":
        return ImageEnhance.Contrast(img).enhance(float(value))
    if kind == "jpeg":
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=int(value))
        buf.seek(0)
        out = Image.open(buf).convert("RGB").copy()
        buf.close()
        return out
    if kind == "resolution":
        s = int(value)
        low = img.resize((s, s), Image.Resampling.BILINEAR)
        return low.resize((224, 224), Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown corruption type: {kind}")
