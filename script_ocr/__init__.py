"""Script-Aware OCR package."""

from script_ocr.pipeline import process_image
from script_ocr.schema import LineResult

__all__ = ["LineResult", "process_image"]
