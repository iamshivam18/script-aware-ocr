# Script-Aware OCR for Indian Documents

Photo or scan -> preprocess -> split into lines -> **identify the script of each line** -> OCR with the matching engine -> text per line with its script.

The only model we train is the script classifier. OCR uses pretrained Tesseract.
Scope this week: Devanagari, Bengali, Latin (change in `script_ocr/config.py`).

## Setup

Windows (VS Code terminal, PowerShell):

1. Install Python 3.10+ and **Tesseract 5** (UB Mannheim installer: https://github.com/UB-Mannheim/tesseract/wiki). Language data for Hindi, Bengali and English goes in `data/tessdata/` (`hin.traineddata`, `ben.traineddata`, `eng.traineddata`). If `tesseract` is not on your PATH, the code also looks in `C:\Program Files\Tesseract-OCR\`, or you can set the `TESSERACT_CMD` environment variable.
2. In the project folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q
python scripts/generate_synthetic.py --per-script 600     # makes data/synthetic/
python scripts/run_page.py my_page.png                    # try the pipeline on an image
```

To run the Streamlit demo:

```powershell
streamlit run demo/app.py
```

In VS Code, choose the `.venv` interpreter (Ctrl+Shift+P, "Python: Select Interpreter"). Mac/Linux use the same commands, with `source .venv/bin/activate`.

## The one function everyone codes against

```python
from script_ocr.pipeline import process_image
results = process_image("page.png")   # list of LineResult
# LineResult: index, bbox (x,y,w,h), script, script_confidence, text
```

Do not change this signature or `LineResult` without telling the team.
Until the classifier is trained (Day 3) it returns `devanagari` with confidence 0.0, so the demo can already be built.
