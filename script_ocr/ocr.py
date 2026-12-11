"""Tesseract OCR wrapper for script-aware line recognition."""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytesseract
from PIL import Image

from script_ocr.config import (
    SCRIPT_TO_TESSERACT_LANG,
    TESSDATA_DIR,
    resolve_tesseract_cmd,
)


def _configure_tesseract() -> str:
    cmd = resolve_tesseract_cmd()
    if not cmd:
        raise RuntimeError(
            "Tesseract executable not found. Install Tesseract 5, add it to PATH, "
            "or set TESSERACT_CMD."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    return cmd


def _build_tesseract_config(lang: str, psm: int) -> str:
    local_traineddata = TESSDATA_DIR / f"{lang}.traineddata"
    if local_traineddata.exists():
        os.environ["TESSDATA_PREFIX"] = str(TESSDATA_DIR)
    return f"--psm {psm}"


def _prepare_line_for_tesseract(line_image: np.ndarray, min_height: int = 48) -> np.ndarray:
    """Upscale small line crops and add white padding so Tesseract LSTM reads cleanly."""
    h, w = line_image.shape[:2]
    img = line_image
    if h > 0 and h < min_height:
        scale = min_height / h
        new_w = max(1, int(round(w * scale)))
        img = cv2.resize(img, (new_w, min_height), interpolation=cv2.INTER_CUBIC)
    pad_val = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(img, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=pad_val)


def ocr_line(line_image: np.ndarray, script: str) -> str:
    """Run Tesseract OCR on a single line image using the engine for `script`."""
    _configure_tesseract()
    lang = SCRIPT_TO_TESSERACT_LANG.get(script)
    if lang is None:
        raise ValueError(f"Unsupported script: {script!r}")

    prepared = _prepare_line_for_tesseract(line_image)
    pil_img = Image.fromarray(prepared)
    text = pytesseract.image_to_string(
        pil_img, lang=lang, config=_build_tesseract_config(lang=lang, psm=7)
    ).strip()
    if not text:
        text = pytesseract.image_to_string(
            pil_img, lang=lang, config=_build_tesseract_config(lang=lang, psm=13)
        ).strip()
    return text


def ocr_page_plain(image: np.ndarray, lang: str = "eng") -> str:
    """Run plain page-level Tesseract OCR (used for baseline comparison)."""
    _configure_tesseract()
    pil_img = Image.fromarray(image)
    config = _build_tesseract_config(lang=lang, psm=3)
    text = pytesseract.image_to_string(pil_img, lang=lang, config=config)
    return text.strip()
