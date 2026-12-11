"""End-to-end script-aware OCR pipeline."""

from __future__ import annotations

from script_ocr.classifier import predict_script
from script_ocr.ocr import ocr_line
from script_ocr.preprocess import ImageInput, preprocess_image
from script_ocr.schema import LineResult
from script_ocr.segment import crop_line, segment_lines


def process_image(image_path: ImageInput) -> list[LineResult]:
    """Process a document image into script-tagged OCR line results.

    Do not change this function signature or `LineResult` without telling the team.
    """
    gray, binary = preprocess_image(image_path)
    bboxes = segment_lines(binary)

    results: list[LineResult] = []
    for idx, bbox in enumerate(bboxes):
        line_img = crop_line(gray, bbox)
        script, confidence = predict_script(line_img)
        text = ocr_line(line_img, script=script)
        results.append(
            LineResult(
                index=idx,
                bbox=bbox,
                script=script,
                script_confidence=confidence,
                text=text,
            )
        )

    return results
