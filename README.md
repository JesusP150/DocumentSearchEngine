# Document Search

Search PDFs using natural-language questions. The app reads scanned text with
OCR and compares semantic search with keyword search. Results show matching
passages and their original document pages.

## Setup

Install **Python 3.11 or newer**. Extract this folder and open a terminal inside it.
The commands below install the dependencies from `pyproject.toml` into your own
`.venv` folder. Git ignores this folder, local documents, and downloaded models.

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

Open **http://127.0.0.1:8000**. Upload a PDF or click **Load reference documents**,
click **Prepare semantic search**, then enter a question.

The first run needs internet access to download the models. Keep the terminal
open while using the app. Press **Ctrl+C** to stop it.

## Reference documents

The button loads three original NIST PDFs (23 pages total):

- [Cloud Computing Definition, SP 800-145](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-145.pdf)
- [Small Business Cybersecurity, SP 1300](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1300.pdf)
- [Cybersecurity Supply Chain Risk Management, SP 1305](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1305.pdf)

The first load needs internet access and may take a few minutes to process.
PDFs are cached in `data/demo/` and excluded from Git. Existing documents stay
in your collection; you can remove the old fictional samples from the library.

## Citations and acknowledgements

Uses [Docling](https://github.com/docling-project/docling),
[Sentence Transformers](https://sbert.net/),
[PyMuPDF](https://pymupdf.readthedocs.io/) and
[FastAPI](https://fastapi.tiangolo.com/).
Development used OpenAI Codex assistance.
