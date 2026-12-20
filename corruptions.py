"""Model-independent corruption transforms from the experiment protocol.

Input: RGB Pillow image already resized to 224 x 224 (as in the experiment).
This module contains no dataset files, photographs or annotations.
"""
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

CONDITIONS = ("clean", "gaussian_blur", "gaussian_noise", "dark", "bright", "rotation")

def corrupt_image(img, condition="clean", index=0):
    if condition == "clean":
        return img.copy()
    if condition == "gaussian_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.0))
    if condition == "gaussian_noise":
        rng = np.random.default_rng(10000 + index)
        pixels = np.asarray(img, dtype=np.float32) / 255.0
        pixels = np.clip(pixels + rng.normal(0, 0.08, pixels.shape), 0, 1)
        return Image.fromarray((pixels * 255).round().astype(np.uint8))
    if condition == "dark":
        return ImageEnhance.Brightness(img).enhance(0.60)
    if condition == "bright":
        return ImageEnhance.Brightness(img).enhance(1.40)
    if condition == "rotation":
        return img.rotate(15, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    raise ValueError(f"Unknown corruption: {condition}")
