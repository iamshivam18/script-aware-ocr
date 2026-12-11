"""Run the script-aware OCR pipeline on a single page image."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script_ocr.pipeline import process_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Run script-aware OCR on a page image.")
    parser.add_argument("image", type=Path, help="Path to page image.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of text.")
    args = parser.parse_args()

    results = process_image(args.image)
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
        return

    if not results:
        print("No text lines detected.")
        return

    for line in results:
        print(
            f"[{line.index:02d}] ({line.script}, conf={line.script_confidence:.2f}, "
            f"bbox={line.bbox}) {line.text}"
        )


if __name__ == "__main__":
    main()
