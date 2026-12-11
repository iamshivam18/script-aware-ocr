"""Generate synthetic text-line images for training the script classifier."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script_ocr.config import CORPUS_DIR, FONTS_DIR, SCRIPTS, SYNTHETIC_DIR

WINDOWS_FALLBACK_FONTS: dict[str, list[Path]] = {
    "devanagari": [Path(r"C:\Windows\Fonts\Nirmala.ttc")],
    "bengali": [Path(r"C:\Windows\Fonts\Nirmala.ttc")],
    "latin": [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\arialbd.ttf"),
        Path(r"C:\Windows\Fonts\times.ttf"),
        Path(r"C:\Windows\Fonts\timesbd.ttf"),
        Path(r"C:\Windows\Fonts\georgia.ttf"),
        Path(r"C:\Windows\Fonts\Nirmala.ttc"),
    ],
}


def _find_fonts(script: str) -> list[Path]:
    candidates: list[Path] = []
    script_font_dir = FONTS_DIR / script
    for search_dir in (script_font_dir, FONTS_DIR):
        if search_dir.exists():
            for ext in ("*.ttf", "*.ttc", "*.otf"):
                candidates.extend(sorted(search_dir.glob(ext)))
    for fallback in WINDOWS_FALLBACK_FONTS.get(script, []):
        if fallback.exists() and fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _load_corpus(script: str) -> list[str]:
    corpus_file = CORPUS_DIR / f"{script}.txt"
    if not corpus_file.exists():
        raise FileNotFoundError(f"Seed corpus missing: {corpus_file}")
    lines = [ln.strip() for ln in corpus_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Seed corpus is empty: {corpus_file}")
    return lines


@lru_cache(maxsize=64)
def _get_font(font_path_str: str | None, font_size: int, font_index: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if font_path_str is None:
        return ImageFont.load_default()
    return ImageFont.truetype(font_path_str, size=font_size, index=font_index)


def _render_line(
    text: str,
    font_path: Path | None,
    rng: random.Random,
) -> Image.Image:
    font_size = rng.randint(24, 38)
    font_index = 1 if (font_path is not None and font_path.suffix.lower() == ".ttc" and rng.random() < 0.35) else 0
    font = _get_font(str(font_path) if font_path is not None else None, font_size, font_index)

    # Measure text bounding box
    dummy = Image.new("L", (10, 10), color=255)
    draw_dummy = ImageDraw.Draw(dummy)
    bbox = draw_dummy.textbbox((0, 0), text, font=font)
    text_w = max(20, bbox[2] - bbox[0])
    text_h = max(16, bbox[3] - bbox[1])

    pad_x = rng.randint(10, 24)
    pad_y = rng.randint(8, 16)
    bg_val = rng.randint(235, 255)
    ink_val = rng.randint(0, 45)

    img = Image.new("L", (text_w + 2 * pad_x, text_h + 2 * pad_y), color=bg_val)
    draw = ImageDraw.Draw(img)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink_val, font=font)

    angle = rng.uniform(-1.5, 1.5)
    if abs(angle) > 0.2:
        img = img.rotate(angle, expand=True, fillcolor=bg_val)

    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    # Add light morphological thickness variation (simulates bold/thin print) and sensor noise.
    arr = np.array(img, dtype=np.uint8)
    if rng.random() < 0.25:
        kernel = np.ones((2, 2), np.uint8)
        arr = cv2.erode(arr, kernel, iterations=1)  # thicker dark ink
    arr_i = arr.astype(np.int16)
    noise = np.random.default_rng(rng.randint(0, 10_000_000)).normal(0, 4.0, size=arr_i.shape)
    arr_u8 = np.clip(arr_i + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr_u8, mode="L")


def generate(per_script: int, output_dir: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[tuple[str, str, str]] = []

    for script in SCRIPTS:
        lines = _load_corpus(script)
        fonts = _find_fonts(script)
        script_dir = output_dir / script
        script_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(per_script):
            text = rng.choice(lines)
            # Sample a random word-slice sometimes to vary line lengths
            words = text.split()
            if len(words) > 4 and rng.random() < 0.5:
                start = rng.randint(0, len(words) - 3)
                end = rng.randint(start + 2, len(words))
                text = " ".join(words[start:end])

            font_path = rng.choice(fonts) if fonts else None
            img = _render_line(text, font_path, rng)
            filename = f"{script}_{idx:04d}.png"
            img.save(script_dir / filename)
            manifest_rows.append((f"{script}/{filename}", script, text))

    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "script", "text"])
        writer.writerows(manifest_rows)

    print(f"Generated {len(manifest_rows)} synthetic line images in {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic script-line images.")
    parser.add_argument("--per-script", type=int, default=600, help="Images per script.")
    parser.add_argument("--output-dir", type=Path, default=SYNTHETIC_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(per_script=args.per_script, output_dir=args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
