"""Validate a PDF, run Docling OCR and retain its page-linked content."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from threading import RLock

import pymupdf

PARSER_NAME = "Docling OCR/layout v2"
PIPELINE_VERSION = "docling-ocr-v2"
MAX_PAGES = 400
MAX_FIGURES = 100
_converter_lock = RLock()


class ParsingError(ValueError):
    pass


@dataclass
class PageContent:
    page: int
    text: str
    tables: list[str] = field(default_factory=list)


@dataclass
class Figure:
    page: int
    name: str
    png: bytes
    caption: str = "Embedded image; no generated description."


@dataclass
class ParsedDocument:
    pages: list[PageContent]
    figures: list[Figure]
    warnings: list[str]
    parser: str


def parse_pdf(data: bytes) -> ParsedDocument:
    """Validate first. Convert only after the file passes the basic PDF checks."""
    _validate_pdf(data)
    try:
        with _converter_lock:
            return _parse_docling(data)
    except ParsingError:
        raise
    except Exception as error:
        raise ParsingError(
            "OCR processing failed. Check the PDF and OCR model downloads, then retry. "
            "The previous document data, if any, was retained."
        ) from error


def chunk_text(text: str, words: int = 110, overlap: int = 20) -> list[str]:
    """Keep overlapping word windows within the current page."""
    if words <= 0 or not 0 <= overlap < words:
        raise ValueError("Require words > 0 and 0 <= overlap < words.")
    tokens = text.split()
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + words, len(tokens))
        chunks.append(" ".join(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def _validate_pdf(data: bytes):
    if not data.lstrip().startswith(b"%PDF-"):
        raise ParsingError("This file is not a PDF.")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise ParsingError(
                    "Unlock this password-protected PDF before uploading it."
                )
            if not 0 < len(document) <= MAX_PAGES:
                raise ParsingError("Please upload a PDF containing 1–400 pages.")
    except ParsingError:
        raise
    except Exception as error:
        raise ParsingError(
            "The PDF could not be opened. It may be damaged or unsupported."
        ) from error


@lru_cache(maxsize=1)
def _get_converter():
    """Load OCR/layout models once and reuse them across uploads."""
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import (
            PdfPipelineOptions,
            RapidOcrOptions,
        )
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as error:
        raise ParsingError(
            "Install the project dependencies with: python -m pip install -e ."
        ) from error
    options = PdfPipelineOptions()
    options.do_ocr = True
    options.ocr_options = RapidOcrOptions(backend="onnxruntime")
    options.do_table_structure = True
    options.generate_picture_images = True
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def _parse_docling(data: bytes) -> ParsedDocument:
    from docling.datamodel.base_models import DocumentStream

    source = DocumentStream(name="document.pdf", stream=BytesIO(data))
    result = _get_converter().convert(source)
    status = str(result.status.value)
    if status not in {"success", "partial_success"}:
        raise ParsingError("Docling could not convert this PDF.")
    return _collect_content(result.document, status)


def _collect_content(document, status) -> ParsedDocument:
    pages = {int(number): PageContent(int(number), "") for number in document.pages}
    warnings = []
    figures = []
    if status == "partial_success":
        warnings.append(
            "Docling reported a partial conversion; check the extracted content."
        )

    for item, _level in document.iterate_items():
        if not getattr(item, "prov", None):
            continue
        page_numbers = sorted({source.page_no for source in item.prov})
        if len(page_numbers) > 1:
            warnings.append(
                f"A block spans pages {page_numbers}; its source is labeled with its first page."
            )
        number = page_numbers[0]
        page = pages.setdefault(number, PageContent(number, ""))
        _add_item(item, page, document, figures)

    for page in pages.values():
        if not page.text.strip() and not page.tables:
            warnings.append(
                f"Page {page.page}: OCR found no readable text. Check the original page."
            )
    ordered_pages = [pages[number] for number in sorted(pages)]
    return ParsedDocument(ordered_pages, figures, warnings, PARSER_NAME)


def _add_item(item, page, document, figures):
    label = str(getattr(item, "label", ""))
    if "table" in label:
        page.tables.append(item.export_to_markdown(doc=document))
    elif "picture" in label:
        _add_figure(item, page, document, figures)
    elif getattr(item, "text", None):
        page.text += "\n" + item.text


def _add_figure(item, page, document, figures):
    if len(figures) >= MAX_FIGURES:
        return
    image = item.get_image(document)
    if image is None:
        return
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    caption = item.caption_text(doc=document)
    name = f"page-{page.page}-figure-{len(figures) + 1}.png"
    figures.append(
        Figure(page.page, name, buffer.getvalue(), caption or "Extracted figure.")
    )
    if caption:
        page.text += "\n" + caption
