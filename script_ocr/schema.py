"""Data schemas for Script-Aware OCR."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class LineResult:
    """OCR result for a single segmented text line."""

    index: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    script: str
    script_confidence: float
    text: str

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-serializable dictionary."""
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data
