"""Script classifier for segmented text lines."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from script_ocr.config import (
    CLASSIFIER_MODEL_PATH,
    DEFAULT_CONFIDENCE,
    DEFAULT_SCRIPT,
    SCRIPTS,
)

FEATURE_HEIGHT = 32
FEATURE_WIDTH = 128


def _extract_window_features(window: np.ndarray) -> np.ndarray:
    """Extract structural + gradient features from a fixed (32, 128) ink window."""
    # 1. Horizontal projection profile (32 dims) + summary stats (3 dims).
    horiz_proj = window.mean(axis=1)
    peak_row = int(np.argmax(horiz_proj))
    # Align profile so the strongest horizontal bar (shirorekha) is at index 8.
    aligned_horiz = np.roll(horiz_proj, 8 - peak_row)
    horiz_stats = np.array(
        [
            float(horiz_proj.max()),
            float(np.percentile(horiz_proj, 90)),
            float((horiz_proj > 0.35).mean()),
        ],
        dtype=np.float32,
    )

    # 2. Horizontal run-length distribution (captures continuous shirorekha vs curved/broken strokes).
    bin_win = (window > 0.3).astype(np.uint8)
    long_runs = 0
    med_runs = 0
    total_ink_rows = 0
    for row in bin_win:
        if row.sum() == 0:
            continue
        total_ink_rows += 1
        padded = np.pad(row, (1, 1), constant_values=0)
        diffs = np.diff(padded.astype(np.int8))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        lengths = ends - starts
        if lengths.size > 0:
            max_len = int(lengths.max())
            if max_len >= 18:
                long_runs += 1
            elif max_len >= 8:
                med_runs += 1
    denom = max(1, total_ink_rows)
    run_stats = np.array([long_runs / denom, med_runs / denom], dtype=np.float32)

    # 3. Vertical stem ratio (Devanagari khadi pai vs Bengali curved/diagonal strokes).
    col_ink_frac = bin_win.mean(axis=0)
    vert_stem_stats = np.array(
        [
            float((col_ink_frac >= 0.45).mean()),
            float((col_ink_frac >= 0.60).mean()),
        ],
        dtype=np.float32,
    )

    # 4. Sobel gradient orientation histograms across 4 horizontal bands (4 x 16 = 64 dims).
    gx = cv2.Sobel(window, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(window, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    hists: list[np.ndarray] = []
    band_h = FEATURE_HEIGHT // 4
    for b in range(4):
        y0 = b * band_h
        y1 = (b + 1) * band_h if b < 3 else FEATURE_HEIGHT
        h, _ = np.histogram(ang[y0:y1], bins=16, range=(0.0, 360.0), weights=mag[y0:y1])
        s = h.sum()
        hists.append(h / s if s > 0 else h)

    # 5. Spatial grid 8x16 (128 dims).
    grid = cv2.resize(window, (16, 8), interpolation=cv2.INTER_AREA).flatten()

    return np.concatenate([aligned_horiz, horiz_stats, run_stats, vert_stem_stats, grid, *hists]).astype(np.float32)


def extract_line_features(line_image: np.ndarray) -> np.ndarray:
    """Extract padding- and width-invariant features from a line image."""
    if line_image.ndim == 3:
        gray = cv2.cvtColor(line_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = line_image

    # Normalize to ink=1, bg=0.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    ink = (255 - binary).astype(np.float32) / 255.0

    # Tightly crop to ink bounding box so padding differences do not shift features.
    ys, xs = np.where(ink > 0.1)
    if ys.size > 0 and xs.size > 0:
        ink = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    h, w = ink.shape
    scale = FEATURE_HEIGHT / max(1, h)
    new_w = max(8, int(round(w * scale)))
    scaled = cv2.resize(ink, (new_w, FEATURE_HEIGHT), interpolation=cv2.INTER_AREA)

    if new_w <= FEATURE_WIDTH:
        padded = np.zeros((FEATURE_HEIGHT, FEATURE_WIDTH), dtype=np.float32)
        padded[:, :new_w] = scaled
        return _extract_window_features(padded)

    # Slide fixed-width windows across long lines and average features.
    stride = FEATURE_WIDTH // 2
    feats: list[np.ndarray] = []
    for x0 in range(0, new_w - FEATURE_WIDTH + 1, stride):
        feats.append(_extract_window_features(scaled[:, x0 : x0 + FEATURE_WIDTH]))
    if (new_w - FEATURE_WIDTH) % stride != 0:
        feats.append(_extract_window_features(scaled[:, -FEATURE_WIDTH:]))
    return np.mean(feats, axis=0).astype(np.float32)


@lru_cache(maxsize=2)
def _load_model(model_path_str: str) -> Pipeline | None:
    path = Path(model_path_str)
    if not path.exists():
        return None
    return joblib.load(path)


def clear_classifier_cache() -> None:
    """Clear the cached classifier model (useful after retraining)."""
    _load_model.cache_clear()


def predict_script(
    line_image: np.ndarray,
    model_path: Path = CLASSIFIER_MODEL_PATH,
) -> tuple[str, float]:
    """Predict (script, confidence) for a cropped line image.

    Until the classifier is trained, returns (DEFAULT_SCRIPT, 0.0) so
    downstream consumers (demo, evaluation) can run immediately.
    """
    model = _load_model(str(model_path))
    if model is None:
        return DEFAULT_SCRIPT, DEFAULT_CONFIDENCE

    features = extract_line_features(line_image).reshape(1, -1)
    probs = model.predict_proba(features)[0]
    best_idx = int(np.argmax(probs))
    script = str(model.classes_[best_idx])
    confidence = float(probs[best_idx])
    return script, round(confidence, 4)


def train_classifier(
    synthetic_dir: Path,
    model_path: Path = CLASSIFIER_MODEL_PATH,
) -> dict[str, object]:
    """Train a script classifier from data/synthetic/<script>/*.png."""
    X: list[np.ndarray] = []
    y: list[str] = []

    for script in SCRIPTS:
        script_dir = synthetic_dir / script
        if not script_dir.exists():
            continue
        for img_path in sorted(script_dir.glob("*.png")):
            data = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            X.append(extract_line_features(img))
            y.append(script)

    if len(set(y)) < 2:
        raise ValueError(
            f"Need samples from at least 2 scripts in {synthetic_dir} to train; found {set(y)}"
        )

    X_arr = np.vstack(X)
    y_arr = np.array(y)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    max_iter=300,
                    early_stopping=len(y_arr) >= 60,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )
    clf.fit(X_arr, y_arr)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    clear_classifier_cache()

    train_acc = float((clf.predict(X_arr) == y_arr).mean())
    return {
        "samples": len(y_arr),
        "classes": sorted(set(y)),
        "train_accuracy": round(train_acc, 4),
        "model_path": str(model_path),
    }
