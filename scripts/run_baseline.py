"""Run plain Tesseract OCR baseline on test images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script_ocr.config import BASELINE_DIR, REAL_TEST_DIR
from script_ocr.ocr import ocr_page_plain
from script_ocr.preprocess import preprocess_image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run plain Tesseract baseline.")
    parser.add_argument("--input-dir", type=Path, default=REAL_TEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=BASELINE_DIR)
    parser.add_argument("--lang", type=str, default="eng", help="Tesseract language code.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(
        p for p in args.input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ) if args.input_dir.exists() else []

    if not images:
        print(f"No images found in {args.input_dir}")
        return

    for img_path in images:
        gray, _ = preprocess_image(img_path)
        text = ocr_page_plain(gray, lang=args.lang)
        out_path = args.output_dir / f"{img_path.stem}.txt"
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
