# Document Search

Search PDFs using natural-language questions. The app reads scanned text with
OCR and compares semantic search with keyword search. Results show matching
passages and their original document pages.

## Setup

Install **Python 3.11 or newer**. Extract this folder and open a terminal inside it.

### Mac

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python run.py
```

### Windows Command Prompt

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe run.py
```

Open **http://127.0.0.1:8000**. Upload a PDF or load the sample collection,
click **Prepare semantic search**, then enter a question.

The first run needs internet access to download the models. Keep the terminal
open while using the app. Press **Ctrl+C** to stop it.

## Citations and acknowledgements

Uses [Docling](https://github.com/docling-project/docling),
[Sentence Transformers](https://sbert.net/),
[PyMuPDF](https://pymupdf.readthedocs.io/) and
[FastAPI](https://fastapi.tiangolo.com/).
Development used OpenAI Codex assistance.
