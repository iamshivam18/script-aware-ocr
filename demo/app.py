"""Streamlit demo app: upload an image, see detected script + text per line."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script_ocr.pipeline import process_image

SCRIPT_COLORS = {
    "devanagari": (220, 68, 55),
    "bengali": (15, 157, 88),
    "latin": (66, 133, 244),
}


def main() -> None:
    st.set_page_config(page_title="Script-Aware OCR", layout="wide")
    st.title("Script-Aware OCR for Indian Documents")
    st.caption("Upload a document page to segment lines, identify scripts, and run Tesseract OCR.")

    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "tiff", "bmp"])
    if uploaded is None:
        return

    pil_img = Image.open(uploaded).convert("RGB")
    results = process_image(pil_img)

    annotated = np.array(pil_img).copy()
    for line in results:
        x, y, w, h = line.bbox
        color = SCRIPT_COLORS.get(line.script, (128, 128, 128))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            annotated,
            f"#{line.index} {line.script}",
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Detected Lines")
        st.image(annotated, use_container_width=True)

    with col2:
        st.subheader(f"Extracted Text ({len(results)} lines)")
        if not results:
            st.info("No lines detected.")
        for line in results:
            st.markdown(
                f"**Line {line.index}** · `{line.script}` "
                f"(conf: `{line.script_confidence:.2f}`)"
            )
            st.code(line.text or "(empty)", language=None)


if __name__ == "__main__":
    main()
