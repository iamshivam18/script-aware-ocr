# Teammate Tasks

## 1. Real Test Data (`data/real_test/`)
- Collect 30–50 real cropped line images across Devanagari, Bengali, and Latin.
- Save them in `data/real_test/` and create `data/real_test/labels.csv` with columns:
  ```csv
  filename,script,text
  line_001.png,devanagari,भारत एक विशाल देश है।
  line_002.png,bengali,বাংলা ভারতের একটি ভাষা।
  line_003.png,latin,Government of India
  ```
- Note: Synthetic data (`data/synthetic/`) is for training the classifier only. Always report accuracy on real, hand-labelled lines.

## 2. Plain Tesseract Baseline (`scripts/run_baseline.py`)
- Run `python scripts/run_baseline.py --input-dir data/real_test --output-dir outputs/baseline --lang eng`
- Verify one `.txt` file is generated per test image in `outputs/baseline/`.

## 3. Demo App (`demo/app.py`)
- Run `streamlit run demo/app.py`
- Upload an image and verify it displays bounding boxes, predicted script, confidence, and OCR text per line.
