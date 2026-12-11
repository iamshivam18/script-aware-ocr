"""Evaluation metrics (CER, WER, script accuracy) for Script-Aware OCR."""

from __future__ import annotations

import csv
from pathlib import Path

from script_ocr.classifier import predict_script
from script_ocr.ocr import ocr_line
from script_ocr.preprocess import preprocess_image


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER)."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return _levenshtein(reference, hypothesis) / len(reference)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER)."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def evaluate_script_accuracy(y_true: list[str], y_pred: list[str]) -> float:
    """Compute exact-match script classification accuracy."""
    if not y_true:
        return 0.0
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct / len(y_true)


def evaluate_real_test(labels_csv: Path, run_ocr: bool = True) -> dict[str, object]:
    """Evaluate classifier (and optionally OCR) on hand-labelled real line images.

    Expected CSV columns: filename, script, text (text optional if run_ocr=False).
    """
    if not labels_csv.exists():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

    base_dir = labels_csv.parent
    y_true: list[str] = []
    y_pred: list[str] = []
    cers: list[float] = []
    wers: list[float] = []

    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_path = base_dir / row["filename"]
            gray, _ = preprocess_image(img_path)
            pred_script, _ = predict_script(gray)

            y_true.append(row["script"].strip().lower())
            y_pred.append(pred_script)

            if run_ocr and row.get("text"):
                hyp = ocr_line(gray, script=pred_script)
                ref = row["text"].strip()
                cers.append(character_error_rate(ref, hyp))
                wers.append(word_error_rate(ref, hyp))

    return {
        "num_samples": len(y_true),
        "script_accuracy": round(evaluate_script_accuracy(y_true, y_pred), 4),
        "mean_cer": round(sum(cers) / len(cers), 4) if cers else None,
        "mean_wer": round(sum(wers) / len(wers), 4) if wers else None,
    }
