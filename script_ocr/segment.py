"""Line segmentation using horizontal projection profiles."""

from __future__ import annotations

import cv2
import numpy as np


def _find_runs(mask: np.ndarray, min_gap: int = 2) -> list[tuple[int, int]]:
    """Find contiguous True runs in a 1D boolean array, bridging tiny gaps."""
    if mask.size == 0:
        return []

    bridged = mask.copy()
    if min_gap > 0:
        false_start = None
        for idx, val in enumerate(bridged):
            if not val and false_start is None:
                false_start = idx
            elif val and false_start is not None:
                if false_start > 0 and (idx - false_start) <= min_gap:
                    bridged[false_start:idx] = True
                false_start = None

    runs: list[tuple[int, int]] = []
    start = None
    for idx, val in enumerate(bridged):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            runs.append((start, idx))
            start = None
    if start is not None:
        runs.append((start, len(bridged)))
    return runs


def segment_lines(
    binary_image: np.ndarray,
    min_height: int = 8,
    min_width: int = 12,
    pad: int = 4,
) -> list[tuple[int, int, int, int]]:
    """Segment a binary (dark-on-white) page image into (x, y, w, h) line boxes."""
    if binary_image.ndim != 2:
        raise ValueError("segment_lines expects a 2D binary/grayscale image")

    height, width = binary_image.shape
    ink = (binary_image < 128).astype(np.uint8)

    # Slight horizontal dilation helps keep diacritics (matras) connected to their line.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    dilated = cv2.dilate(ink, kernel, iterations=1)

    row_counts = dilated.sum(axis=1)
    nonzero_rows = row_counts[row_counts > 0]
    row_thresh = max(4, int(np.percentile(nonzero_rows, 50) * 0.15)) if nonzero_rows.size else 4
    active_rows = row_counts > row_thresh
    y_runs = _find_runs(active_rows, min_gap=0)

    boxes: list[tuple[int, int, int, int]] = []
    for y0, y1 in y_runs:
        if (y1 - y0) < min_height:
            continue

        band = ink[y0:y1, :]
        col_counts = band.sum(axis=0)
        active_cols = np.where(col_counts > 0)[0]
        if active_cols.size == 0:
            continue

        x0 = max(0, int(active_cols[0]) - pad)
        x1 = min(width, int(active_cols[-1]) + 1 + pad)
        py0 = max(0, y0 - pad)
        py1 = min(height, y1 + pad)

        w = x1 - x0
        h = py1 - py0
        ink_ratio = float(band[:, active_cols[0] : active_cols[-1] + 1].mean())
        if w >= min_width and h >= min_height and ink_ratio >= 0.03:
            boxes.append((x0, py0, w, h))

    return boxes


def crop_line(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Crop a (x, y, w, h) bounding box from an image."""
    x, y, w, h = bbox
    return image[y : y + h, x : x + w]
