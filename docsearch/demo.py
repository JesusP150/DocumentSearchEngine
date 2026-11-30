"""Download real reference PDFs once, then reuse the local copies."""

from pathlib import Path

import httpx
import pymupdf


SAMPLE_DOCUMENTS = [
    (
        "NIST - Cloud Computing Definition.pdf",
        "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-145.pdf",
    ),
    (
        "NIST - Small Business Cybersecurity.pdf",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1300.pdf",
    ),
    (
        "NIST - Cybersecurity Supply Chain Risk Management.pdf",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1305.pdf",
    ),
]


class DemoError(RuntimeError):
    pass


def demo_pdfs(cache_dir: Path):
    """Yield original NIST PDFs; downloaded documents stay in the data folder."""
    for filename, url in SAMPLE_DOCUMENTS:
        path = cache_dir / filename
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            data = path.read_bytes() if path.exists() else b""
            if not _readable_pdf(data):
                data = _download_pdf(url, filename)
                temporary = path.with_suffix(".pdf.part")
                temporary.write_bytes(data)
                temporary.replace(path)
        except OSError as error:
            raise DemoError(
                "The reference PDFs could not be saved in the local data folder. "
                "Check available disk space and folder permissions."
            ) from error
        yield filename, data


def _download_pdf(url, filename):
    try:
        response = httpx.get(url, follow_redirects=True, timeout=60)
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise DemoError(
            f"Could not download {filename}. The first load needs internet access "
            "to nvlpubs.nist.gov. Retry, or download the PDF from the README link "
            "and upload it yourself. Documents already loaded are kept."
        ) from error
    if not _readable_pdf(response.content):
        raise DemoError(
            f"The download for {filename} was not a readable PDF. "
            "Retry later or upload the original PDF yourself."
        )
    return response.content


def _readable_pdf(data):
    if not data.lstrip().startswith(b"%PDF-"):
        return False
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return not document.needs_pass and 0 < len(document) <= 400
    except pymupdf.FileDataError:
        return False
