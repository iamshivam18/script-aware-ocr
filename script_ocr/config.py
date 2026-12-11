"""Configuration for Script-Aware OCR."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
REAL_TEST_DIR = DATA_DIR / "real_test"
TESSDATA_DIR = DATA_DIR / "tessdata"
FONTS_DIR = DATA_DIR / "fonts"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
BASELINE_DIR = OUTPUTS_DIR / "baseline"
MODELS_DIR = PROJECT_ROOT / "models"
CLASSIFIER_MODEL_PATH = MODELS_DIR / "script_classifier.joblib"

# Scope this week: Devanagari, Bengali, Latin
SCRIPTS: tuple[str, ...] = ("devanagari", "bengali", "latin")

SCRIPT_TO_TESSERACT_LANG: dict[str, str] = {
    "devanagari": "hin",
    "bengali": "ben",
    "latin": "eng",
}

DEFAULT_SCRIPT = "devanagari"
DEFAULT_CONFIDENCE = 0.0

WINDOWS_TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def resolve_tesseract_cmd() -> str | None:
    """Locate the Tesseract executable via env var, PATH, or default Windows install."""
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and Path(env_cmd).exists():
        return env_cmd

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd

    if WINDOWS_TESSERACT_PATH.exists():
        return str(WINDOWS_TESSERACT_PATH)

    return None
