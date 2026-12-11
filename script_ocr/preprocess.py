"""Image loading and preprocessing for document pages."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

ImageInput = Union[str, Path, np.ndarray, Image.Image]


def load_image(image_input: ImageInput) -> np.ndarray:
    """Load an image from a path, PIL Image, or numpy array into a BGR/gray ndarray."""
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        # Use imdecode via np.fromfile so Unicode Windows paths work reliably.
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not decode image: {path}")
        return img

    if isinstance(image_input, Image.Image):
        rgb = np.array(image_input.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image_input, np.ndarray):
        if image_input.size == 0:
            raise ValueError("Input image array is empty")
        return image_input.copy()

    raise TypeError(f"Unsupported image input type: {type(image_input)!r}")


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR or BGRA image to 2D uint8 grayscale."""
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unexpected image shape: {image.shape}")


def preprocess_image(image_input: ImageInput) -> tuple[np.ndarray, np.ndarray]:
    """Return (grayscale, binary_dark_text_on_white) for a page or line image."""
    raw = load_image(image_input)
    gray = to_grayscale(raw)

    # Estimate smooth background to suppress light-gray watermarks and uneven lighting.
    bg = cv2.medianBlur(gray, 31)
    diff = 255 - cv2.absdiff(bg, gray)
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)

    denoised = cv2.GaussianBlur(norm, (3, 3), 0)
    _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure background is white (255) and ink is dark (0).
    if np.mean(otsu) < 127:
        otsu = cv2.bitwise_not(otsu)

    return gray, otsu
