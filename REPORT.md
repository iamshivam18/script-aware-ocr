# Script-Aware OCR for Indian Documents
**Detailed Project, Research Gap & Code Report**

**Date:** 11 December 2026 | **Domain:** Computer Vision • Document Analysis • Script Identification • OCR

---

## Abstract

Multilingual Indian documents—such as government forms, textbooks, notices, and receipts—frequently mix **Devanagari** (Hindi), **Bengali**, and **Latin** (English) on the same page. Standard optical character recognition (OCR) pipelines configured with a single language model fail on non-matching scripts, producing garbled output and high character error rates.

This project, **Script-Aware OCR**, presents a modular line-level OCR pipeline that preprocesses document images, segments pages into individual text lines, classifies the script of each line using a trained neural classifier (`MLPClassifier`), and routes each line to the matching pretrained Tesseract 5 LSTM engine (`hin`, `ben`, or `eng`). Rather than training a full OCR model from scratch, only the lightweight script classifier is trained on synthetic line images (`3,000` samples across 3 scripts).

On a 12-line single-script multilingual benchmark sheet, Script-Aware OCR reduces Mean Character Error Rate (CER) from **41.90%** (plain `eng` baseline) to **0.36%**, and Mean Word Error Rate (WER) from **46.30%** to **2.59%**, while achieving **100%** script classification accuracy across three tested pages (benchmark sheet, Bengali poem page, and Hindi NCERT textbook page).

---

## 1. Executive Summary

Script-Aware OCR is a Python software system and interactive Streamlit prototype that accepts a document page image, detects and segments text lines, identifies the script of each line, and transcribes each line using the corresponding pretrained Tesseract 5 language pack.

The central engineering contribution is the integration and empirical evaluation of:
1. **Watermark-resilient preprocessing** (`medianBlur` background subtraction + Otsu binarization)
2. **Tight-line segmentation** (horizontal dilation + relative row-density thresholding)
3. **Width-invariant script classification** (sliding `128×32` windows with structural, run-length, vertical-stem, and 4-band Sobel features fed to an `MLPClassifier`)
4. **Script-matched Tesseract 5 routing** (bicubic upscaling + border padding + `--psm 7` / `--psm 13` fallback)

All team components—CLI runner, baseline comparison script, evaluation suite, and Streamlit demo—code against a single stable entry point: `process_image(image_path) -> list[LineResult]`.

---

## 2. Problem Statement

Indian administrative, educational, and commercial documents commonly combine multiple scripts on a single page (for example, English headers alongside Hindi or Bengali body text and numerals). Running a single-language OCR engine such as Tesseract `eng` on these pages causes severe recognition errors on Devanagari and Bengali lines.

Conversely, training a full end-to-end multilingual OCR model from scratch requires massive annotated datasets and GPU compute. Furthermore, real-world scans introduce practical challenges:
- **Background watermarks** (e.g., diagonal textbook stamps) that confuse global thresholding.
- **Tightly spaced lines** where ascenders and descenders (*matras*) risk merging adjacent lines.
- **Scale and aspect-ratio mismatch** between short synthetic training phrases and full-width book lines.
- **Low-resolution line crops** (`< 48 px` tall) that cause Tesseract 5 LSTM to return empty output under default `--psm 7`.

This project addresses these challenges by training **only** a line-level script classifier on synthetic data while delegating character recognition to pretrained Tesseract 5.

---

## 3. Scope and Non-Goals

### 3.1 Functional Requirements
1. Accept document images in standard formats (`PNG`, `JPG`, `JPEG`, `TIFF`, `BMP`) via file path, `PIL.Image`, or `numpy.ndarray`.
2. Preprocess images to normalize lighting, suppress faint watermarks, and binarize text.
3. Segment pages into top-to-bottom `(x, y, w, h)` text-line bounding boxes.
4. Classify each line as `devanagari`, `bengali`, or `latin` with a confidence score (defaulting to `("devanagari", 0.0)` when no trained model is present).
5. Route each line crop to pretrained Tesseract 5 (`hin`, `ben`, or `eng`).
6. Return structured `LineResult` objects via `process_image(image_path)`.
7. Generate synthetic line training data across multiple fonts and augmentations.
8. Provide a plain-Tesseract baseline runner, CER/WER/accuracy evaluation tools, unit tests, and an interactive Streamlit web demo.

### 3.2 Non-Functional Requirements
- **Modularity:** Clean separation between preprocessing, segmentation, classification, OCR, and evaluation.
- **Reproducibility:** Deterministic seeded synthetic generation and repeatable `pytest` suite.
- **Portability:** Automatic Tesseract binary discovery via `TESSERACT_CMD`, `PATH`, or `C:\Program Files\Tesseract-OCR\tesseract.exe`, plus local `data/tessdata/` loading via `TESSDATA_PREFIX`.

### 3.3 Out of Scope for v1
- Training or fine-tuning Tesseract LSTM weights.
- Word-level or character-level script switching within a single mixed-script line (e.g., `HINDI / हिंदी`).
- Handwritten text recognition (HTR) or heavily skewed/multi-column newspaper layout analysis.
- Scripts beyond Devanagari, Bengali, and Latin (configurable later in `script_ocr/config.py`).

---

## 4. Research Gap — Carefully Framed

### 4.1 Related Research Areas
1. **Script Identification in Document Images:** Classical texture/projection methods (horizontal *shirorekha* detection, Gabor filters, HOG) and CNN-based patch classifiers for distinguishing Indic scripts.
2. **Multilingual & Script-Aware OCR:** Pipelines that decouple script detection from recognition so off-the-shelf language-specific engines can be reused.
3. **Synthetic Document Generation:** Rendering multi-font, augmented text lines to train classifiers without large manual annotation budgets.

### 4.2 Identified Gap Addressed by This Prototype
While script identification and Tesseract OCR are each well-studied individually, practical student/prototype pipelines often suffer from a **synthetic-to-real domain gap**:
- Classifiers trained on short, padded synthetic snippets fail on full-width printed book lines due to aspect-ratio squashing.
- Single-font synthetic data fails on bold headings or serif book typography.
- Small or tightly spaced line crops silently fail in Tesseract `--psm 7` without upscaling and `--psm 13` fallback.

This project investigates and resolves those integration gaps in a lightweight, CPU-friendly Python pipeline that runs without deep-learning frameworks at inference time.

---

## 5. Research Questions

- **RQ1 — Script Classification:** Can a lightweight `MLPClassifier` trained solely on synthetic multi-font lines accurately distinguish Devanagari, Bengali, and Latin on real printed pages?
- **RQ2 — Domain Generalization:** Does sliding fixed-aspect `128×32` windows with *shirorekha*-aligned projections and vertical-stem ratios close the gap between short synthetic lines and full-width book lines?
- **RQ3 — End-to-End OCR Quality:** How much do CER and WER improve when routing lines to script-matched Tesseract 5 (`hin`, `ben`, `eng`) compared to a plain `eng` baseline?
- **RQ4 — Robustness on Challenging Scans:** How do background subtraction, relative-threshold line segmentation, and `--psm 13` fallback affect watermarked textbooks and tightly spaced poetry?

---

## 6. Objectives

1. Implement a clean, modular `script_ocr` Python package around the shared `process_image()` contract.
2. Build a synthetic text-line generator (`scripts/generate_synthetic.py`) covering serif, sans-serif, regular, and bold fonts with scan-like augmentations.
3. Train and evaluate a width-invariant script classifier (`models/script_classifier.joblib`).
4. Build a plain-Tesseract baseline runner (`scripts/run_baseline.py`) and evaluation metrics (`script_ocr/evaluate.py`).
5. Deliver an interactive Streamlit demo (`demo/app.py`) and automated test suite (`tests/test_pipeline.py`).
6. Document observed metrics, limitations, and next steps for evaluation on `data/real_test/`.

---

## 7. Proposed Architecture

### 7.1 Data Flow and Component Interaction

```
Input Image (path / PIL / ndarray)
   │
   ▼  preprocess_image()  [script_ocr/preprocess.py]
Grayscale + Median-Blur Watermark Suppression + Otsu Binary
   │
   ▼  segment_lines()     [script_ocr/segment.py]
Line Bounding Boxes (x, y, w, h) sorted top-to-bottom
   │
   ▼  for each bbox: crop_line()
   ├──▶ predict_script()  [script_ocr/classifier.py] ──▶ (script, confidence)
   └──▶ ocr_line()        [script_ocr/ocr.py]        ──▶ recognized text
   │
   ▼
list[LineResult]          [script_ocr/pipeline.py]
```

### 7.2 Models Used
1. **Trained Script Classifier (`models/script_classifier.joblib`):**
   - `sklearn.pipeline.Pipeline` with `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=..., n_iter_no_change=15, random_state=42)`.
   - Trained on `3,000` synthetic line images (`1,000` per script).
2. **Pretrained OCR Engines (Tesseract 5 LSTM `tessdata_fast`):**
   - `hin.traineddata` for `devanagari`
   - `ben.traineddata` for `bengali`
   - `eng.traineddata` for `latin` (and plain baseline)
3. **Classical Image Processing (OpenCV):**
   - No ML model is used for preprocessing or segmentation (`cv2.medianBlur`, `cv2.GaussianBlur`, `cv2.threshold`, `cv2.dilate`).

---

## 8. Feature Engineering & Synthetic Data

### 8.1 Width-Invariant Feature Vector (`231` dimensions per `128×32` window)
Each cropped line is thresholded, tightly cropped to its ink bounding box, scaled to height `32 px` (preserving aspect ratio), and sliced into overlapping `128×32` windows (stride `64`). Window features are averaged across the line:

| Feature Group | Dimensions | Purpose |
| --- | --- | --- |
| Peak-aligned horizontal projection + max/p90/bar-fraction | `32 + 3 = 35` | Captures *shirorekha* headline position and strength |
| Horizontal run-length stats (`>= 18 px`, `>= 8 px`) | `2` | Distinguishes continuous top bars from broken/curved strokes |
| Vertical-stem ratios (`>= 45%`, `>= 60%` column ink) | `2` | Separates Devanagari *khadi pai* vertical stems from Bengali curves |
| 4-band Sobel orientation histograms (`16` bins × `4` bands) | `64` | Captures stroke angles across top, upper-mid, lower-mid, and bottom |
| Spatial ink density grid (`8×16`) | `128` | Captures coarse spatial layout |

### 8.2 Synthetic Data Generation (`scripts/generate_synthetic.py`)
- **Seed corpora:** `data/corpus/devanagari.txt` (25 lines), `data/corpus/bengali.txt` (30 lines), `data/corpus/latin.txt` (10 lines).
- **Fonts:** `NotoSerifDevanagari.ttf`, `NotoSerifBengali.ttf`, `Nirmala.ttc` (regular index `0` and bold index `1`), `arial.ttf`, `arialbd.ttf`, `times.ttf`, `timesbd.ttf`, `georgia.ttf`.
- **Augmentations:** Random font sizes (`24–38`), random word-slice cropping, ±1.5° rotation, Gaussian blur, 2×2 morphological erosion (`25%` probability for bold thickness), and Gaussian sensor noise.

---

## 9. Evaluation Plan and Observed Results

### 9.1 Evaluation Metrics (`script_ocr/evaluate.py`)
- **Script Accuracy (`evaluate_script_accuracy`):** Exact-match fraction of predicted line scripts against ground-truth scripts.
- **Character Error Rate (`character_error_rate`):** Levenshtein edit distance at character level divided by reference character length.
- **Word Error Rate (`word_error_rate`):** Levenshtein edit distance at whitespace-tokenized word level divided by reference word count.

### 9.2 Observed Results on Tested Pages

#### Multilingual Benchmark Sheet (12 single-script lines)
| System | Script Accuracy | Mean CER | Mean WER |
| --- | --- | --- | --- |
| **Script-Aware OCR (Ours)** | **100.0%** (`12/12`) | **0.36%** (`0.0036`) | **2.59%** (`0.0259`) |
| **Plain `eng` Tesseract Baseline** | — | **41.90%** (`0.4190`) | **46.30%** (`0.4630`) |

#### Full-Page Script Classification & Line Extraction
| Page Tested | Lines Detected | Script Accuracy | Notes |
| --- | --- | --- | --- |
| Multilingual Benchmark Sheet | 15 (12 single-script) | **100%** (`12/12`) | Both bold Devanagari (`0.98`) and bold Bengali (`0.98`) classified accurately |
| Bengali Poem Page (*বনলতা সেন*) | 20 lines | **100%** (`20/20`) | 0 empty lines after upscaling + `--psm 13` fallback |
| Hindi NCERT Textbook Page | 31 lines | **100%** (`31/31`) | Diagonal watermark suppressed by median-blur preprocessing |

- **Synthetic Training Accuracy (`3,000` lines):** **99.77%** (`0.9977`).
- **Automated Unit Tests (`pytest tests -q`):** **5 passed** (`test_preprocess_and_segment_lines`, `test_untrained_classifier_returns_default`, `test_process_image_contract`, `test_train_and_predict_classifier`, `test_evaluation_metrics`).

---

## 10. Code Included in This Repository

```
script-aware-ocr/
├── script_ocr/
│   ├── __init__.py
│   ├── config.py        # Scripts, Tesseract lang mapping, path & binary resolution
│   ├── schema.py        # LineResult dataclass
│   ├── preprocess.py    # Image loading, watermark suppression, Otsu binarization
│   ├── segment.py       # Horizontal projection line segmentation & cropping
│   ├── classifier.py    # Feature extraction, MLPClassifier training & prediction
│   ├── ocr.py           # Tesseract 5 wrapper (--psm 7 + --psm 13 fallback)
│   ├── pipeline.py      # process_image() orchestrator
│   └── evaluate.py      # CER, WER, script accuracy, evaluate_real_test()
├── scripts/
│   ├── generate_synthetic.py  # Multi-font synthetic line generator
│   ├── run_page.py            # Single-page CLI runner
│   └── run_baseline.py        # Plain Tesseract baseline runner
├── demo/
│   └── app.py           # Streamlit web application
├── data/
│   ├── corpus/          # Seed text files (devanagari.txt, bengali.txt, latin.txt)
│   ├── fonts/           # NotoSerifDevanagari.ttf, NotoSerifBengali.ttf
│   ├── tessdata/        # hin.traineddata, ben.traineddata, eng.traineddata
│   ├── synthetic/       # Generated training images + manifest.csv
│   └── real_test/       # Placeholder for 30-50 hand-labelled real test lines
├── tests/
│   └── test_pipeline.py # Unit & integration tests
├── models/
│   └── script_classifier.joblib
├── outputs/
│   └── baseline/
├── requirements.txt
├── README.md
└── TEAMMATE_TASKS.md
```

### Run Locally (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q
python scripts/generate_synthetic.py --per-script 1000
python scripts/run_page.py my_page.png
streamlit run demo/app.py
```

---

## 11. API Contract

```python
from script_ocr.pipeline import process_image

results = process_image("page.png")
```

Each element in `results` is a `LineResult`:
- `index: int` — zero-based top-to-bottom line index
- `bbox: tuple[int, int, int, int]` — `(x, y, w, h)` pixel coordinates
- `script: str` — `"devanagari"`, `"bengali"`, or `"latin"`
- `script_confidence: float` — predicted class probability (`0.0` if untrained)
- `text: str` — recognized Unicode text from Tesseract

---

## 12. Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Background watermarks merge lines or create false boxes | `31×31` median-blur background subtraction + `ink_ratio >= 0.03` filter |
| Tightly spaced lines merge into tall blocks | Relative row-density threshold (`15%` of median active rows, `min_gap=0`) |
| Short synthetic lines fail to generalize to full-width book lines | Tight ink cropping + aspect-preserving `128×32` sliding windows |
| Bold Devanagari vs. bold Bengali confusion | Multi-font bold synthetic rendering + vertical-stem & 4-band Sobel features + `MLPClassifier` |
| Small line crops return empty text in Tesseract `--psm 7` | Bicubic upscaling (`min_height=48`), white border padding, and `--psm 13` fallback |

---

## 13. Limitations

1. **One Script Per Line:** Inline mixed-script headers (e.g., `ENGLISH / ইংরেজি / हिंदी`) are assigned a single dominant script (`latin`), so non-dominant words on that same line are not transcribed accurately.
2. **Printed Text Scope:** The classifier is trained only on synthetic printed fonts; handwritten text, heavy motion blur, or extreme perspective distortion are not yet supported.
3. **Layout Assumptions:** Horizontal projection segmentation assumes mostly upright, single-column text; heavily skewed pages or multi-column layouts can merge across columns.
4. **Pending Real-Test Dataset:** `data/real_test/labels.csv` (30–50 hand-labelled real cropped lines) is not yet populated for formal held-out evaluation.
5. **Script Coverage:** Currently scoped to 3 scripts (`devanagari`, `bengali`, `latin`).

---

## 14. Future Scope

1. **Formal Real-World Benchmark:** Collect 30–50 real cropped line images in `data/real_test/` with `labels.csv` and run `evaluate_real_test()` against `scripts/run_baseline.py`.
2. **Word-Level Script Routing:** Split lines into word/token bounding boxes when confidence is mixed, allowing inline multilingual lines (`HINDI / हिंदी`) to transcribe both scripts cleanly.
3. **Deskewing & Column Detection:** Add automatic page rotation correction and vertical projection column splitting before line segmentation.
4. **Additional Indian Scripts:** Extend `SCRIPTS` and `SCRIPT_TO_TESSERACT_LANG` in `script_ocr/config.py` to Tamil, Telugu, Gujarati, Kannada, Malayalam, and Gurmukhi, upgrading the classifier to a compact CNN if needed.

---

## 15. Conclusion

Script-Aware OCR demonstrates that decoupling **script identification** from **character recognition** provides a practical, accurate, and lightweight solution for multilingual Indian documents. By combining watermark-resilient OpenCV preprocessing, width-invariant `MLPClassifier` script detection trained on 3,000 synthetic lines, and pretrained Tesseract 5 routing, the system reduces character error rate on the multilingual benchmark sheet from **41.90%** to **0.36%** while keeping the architecture modular, testable, and ready for real-world dataset evaluation.

---

## 16. References & Tools Used

1. **Tesseract OCR 5 & `tessdata_fast`:** [https://github.com/tesseract-ocr/tesseract](https://github.com/tesseract-ocr/tesseract) and [https://github.com/tesseract-ocr/tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast)
2. **OpenCV (`opencv-python`):** [https://opencv.org/](https://opencv.org/)
3. **scikit-learn (`MLPClassifier`, `StandardScaler`):** [https://scikit-learn.org/](https://scikit-learn.org/)
4. **Streamlit:** [https://streamlit.io/](https://streamlit.io/)
5. **Google Noto Serif Fonts (`NotoSerifDevanagari`, `NotoSerifBengali`):** [https://github.com/google/fonts](https://github.com/google/fonts)
