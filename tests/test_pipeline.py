"""Unit and integration tests for script_ocr."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from script_ocr.classifier import (
    clear_classifier_cache,
    predict_script,
    train_classifier,
)
from script_ocr.config import DEFAULT_CONFIDENCE, DEFAULT_SCRIPT
from script_ocr.evaluate import (
    character_error_rate,
    evaluate_script_accuracy,
    word_error_rate,
)
from script_ocr.pipeline import process_image
from script_ocr.preprocess import preprocess_image
from script_ocr.schema import LineResult
from script_ocr.segment import segment_lines


def _make_sample_page(lines: list[str]) -> np.ndarray:
    img = Image.new("L", (640, 60 + 55 * len(lines)), color=255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    y = 25
    for text in lines:
        draw.text((30, y), text, fill=0, font=font)
        y += 55
    return np.array(img)


def test_preprocess_and_segment_lines() -> None:
    page = _make_sample_page(["First line of text", "Second line of text", "Third line"])
    gray, binary = preprocess_image(page)
    assert gray.shape == page.shape
    assert binary.shape == page.shape

    boxes = segment_lines(binary)
    assert len(boxes) == 3
    # Sorted top-to-bottom
    ys = [b[1] for b in boxes]
    assert ys == sorted(ys)


def test_untrained_classifier_returns_default(tmp_path: Path) -> None:
    clear_classifier_cache()
    missing_model = tmp_path / "does_not_exist.joblib"
    dummy_line = np.full((32, 128), 255, dtype=np.uint8)
    script, conf = predict_script(dummy_line, model_path=missing_model)
    assert script == DEFAULT_SCRIPT
    assert conf == DEFAULT_CONFIDENCE


def test_process_image_contract(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("script_ocr.pipeline.ocr_line", lambda img, script: f"mock-{script}")
    monkeypatch.setattr(
        "script_ocr.pipeline.predict_script",
        lambda img: (DEFAULT_SCRIPT, DEFAULT_CONFIDENCE),
    )

    page = _make_sample_page(["Line one", "Line two"])
    page_path = tmp_path / "page.png"
    Image.fromarray(page).save(page_path)

    results = process_image(page_path)
    assert len(results) == 2
    for idx, item in enumerate(results):
        assert isinstance(item, LineResult)
        assert item.index == idx
        assert len(item.bbox) == 4
        assert item.script == DEFAULT_SCRIPT
        assert item.script_confidence == DEFAULT_CONFIDENCE
        assert item.text == f"mock-{DEFAULT_SCRIPT}"


def test_train_and_predict_classifier(tmp_path: Path) -> None:
    clear_classifier_cache()
    synth_dir = tmp_path / "synthetic"
    for script in ("devanagari", "bengali", "latin"):
        sdir = synth_dir / script
        sdir.mkdir(parents=True)
        for i in range(6):
            img = np.full((36, 128), 255, dtype=np.uint8)
            if script == "devanagari":
                img[6:10, 10:118] = 0  # continuous top bar
                img[10:28, 20:110:12] = 0
            elif script == "bengali":
                img[14:18, 10:118] = 0  # mid bar + diagonals
                for k in range(10, 110, 16):
                    img[8:26, k : k + 3] = 0
            else:
                img[8:28, 15:115:8] = 0  # vertical strokes only
            Image.fromarray(img).save(sdir / f"{script}_{i:02d}.png")

    model_path = tmp_path / "model.joblib"
    summary = train_classifier(synth_dir, model_path=model_path)
    assert summary["samples"] == 18
    assert model_path.exists()

    test_img = np.full((36, 128), 255, dtype=np.uint8)
    test_img[8:28, 15:115:8] = 0
    pred_script, conf = predict_script(test_img, model_path=model_path)
    assert pred_script == "latin"
    assert conf > 0.3


def test_evaluation_metrics() -> None:
    assert character_error_rate("hello", "hello") == 0.0
    assert character_error_rate("hello", "hxllo") == 0.2
    assert word_error_rate("one two three", "one four three") == 1 / 3
    assert evaluate_script_accuracy(["latin", "bengali"], ["latin", "devanagari"]) == 0.5
