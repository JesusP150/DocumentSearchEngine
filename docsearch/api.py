"""HTTP endpoints for the browser interface.

create_app wires the parts together. Route groups below cover the workspace,
documents and search. OCR, ranking and database logic live in their own modules.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Literal

import pymupdf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .answers import AnswerError, draft_answer
from .demo import DemoError, demo_pdfs
from .embeddings import EmbeddingError, configured_embedder
from .parsing import PARSER_NAME, PIPELINE_VERSION, ParsingError
from .search import SearchService
from .store import Store

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 30 * 1024 * 1024


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    method: Literal["bm25", "semantic"] = "semantic"
    k: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None


def create_app(data_dir: Path | None = None, embedder=None) -> FastAPI:
    data_dir = (
        data_dir or Path(os.environ.get("DOCSEARCH_DATA_DIR", "data"))
    ).resolve()
    os.environ.setdefault("HF_HOME", str(data_dir / "models"))

    store = Store(data_dir / "library.sqlite3")
    service = SearchService(store, embedder or configured_embedder(data_dir))
    app = FastAPI(title="Semantic Document Search", version="0.2.0")
    app.state.service = service
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    _register_errors(app)
    _register_workspace_routes(app, service)
    _register_document_routes(app, service)
    _register_search_routes(app, service)
    return app


def app_factory():
    return create_app()


def _register_errors(app):
    @app.exception_handler(ParsingError)
    async def parsing_error(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(EmbeddingError)
    async def embedding_error(_request, error):
        logging.getLogger(__name__).exception(
            "Embedding operation failed", exc_info=error
        )
        return JSONResponse({"detail": str(error)}, status_code=503)


def _register_workspace_routes(app, service):
    @app.get("/", include_in_schema=False)
    def home():
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        html = re.sub(
            r'/static/(style\.css|app\.js)(?:\?[^"\s<>]*)?',
            _versioned_asset_url,
            html,
        )
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def status():
        documents = service.documents()
        return {
            "documents": documents,
            "model": service.embedder.model_id,
            "indexed": sum(document["indexed"] for document in documents),
            "passages": sum(document["passages"] for document in documents),
            "pages": sum(document["pages"] for document in documents),
            "parser": PARSER_NAME,
            "pipeline_version": PIPELINE_VERSION,
            "needs_reprocessing": sum(
                document["needs_reprocessing"] for document in documents
            ),
            "answer_model": os.environ.get("DOCSEARCH_OLLAMA_MODEL") or None,
        }

    @app.get("/api/export")
    def export():
        return JSONResponse(
            {"documents": service.documents(), "passages": service.store.passages()},
            headers={"Content-Disposition": 'attachment; filename="passages.json"'},
        )


def _versioned_asset_url(match):
    # Changing a JS/CSS file changes its URL, avoiding stale browser caches.
    filename = match.group(1)
    digest = hashlib.sha256((STATIC / filename).read_bytes()).hexdigest()[:16]
    return f"/static/{filename}?v={digest}"


def _register_document_routes(app, service):
    @app.post("/api/documents")
    async def upload(file: UploadFile):
        try:
            data = await file.read(MAX_UPLOAD_BYTES + 1)
        finally:
            await file.close()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The PDF exceeds the 30 MB upload limit.")
        name = (file.filename or "document.pdf").replace("\\", "/").split("/")[-1][:200]
        return await run_in_threadpool(service.ingest, data, name)

    @app.post("/api/demo")
    def load_demo():
        try:
            with service.lock:
                documents = [
                    service.ingest(data, name)
                    for name, data in demo_pdfs(service.store.path.parent / "demo")
                ]
        except DemoError as error:
            raise HTTPException(502, str(error)) from error
        return {"documents": documents}

    @app.get("/api/documents/{document_id}")
    def document(document_id: str):
        original = _require_document(service, document_id)
        return {
            "id": original["id"],
            "name": original["name"],
            "pages": original["pages"],
            "warnings": json.loads(original["warnings"]),
            "passages": service.store.passages(document_id),
            "figures": service.store.figures(document_id),
        }

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str):
        if not service.delete(document_id):
            raise HTTPException(404, "Document not found.")
        return {"deleted": document_id}

    @app.get("/api/documents/{document_id}/pdf")
    def pdf(document_id: str):
        original = _require_document(service, document_id)
        return Response(
            bytes(original["pdf"]),
            media_type="application/pdf",
            headers={"Content-Disposition": 'inline; filename="document.pdf"'},
        )

    @app.get("/api/documents/{document_id}/pages/{page_number}.png")
    def page_preview(document_id: str, page_number: int):
        original = _require_document(service, document_id)
        if not 1 <= page_number <= original["pages"]:
            raise HTTPException(404, "Page not found.")
        with service.lock:
            png = _render_pdf_page(bytes(original["pdf"]), page_number)
        return Response(png, media_type="image/png")

    @app.get("/api/figures/{figure_id}.png")
    def figure(figure_id: int):
        png = service.store.figure_png(figure_id)
        if png is None:
            raise HTTPException(404, "Image not found.")
        return Response(png, media_type="image/png")


def _require_document(service, document_id):
    document = service.store.document(document_id)
    if document is None:
        raise HTTPException(404, "Document not found.")
    return document


def _render_pdf_page(data, page_number):
    with pymupdf.open(stream=data, filetype="pdf") as document:
        page = document[page_number - 1]
        scale = min(1.5, 1600 / max(page.rect.width, page.rect.height, 1))
        image = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return image.tobytes("png")


def _register_search_routes(app, service):
    @app.post("/api/index")
    def build_index():
        return service.index()

    @app.post("/api/search")
    def search(request: SearchRequest):
        try:
            return service.search(
                request.query, request.method, request.k, request.document_id
            )
        except LookupError as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/answer")
    def answer(request: SearchRequest):
        model = os.environ.get("DOCSEARCH_OLLAMA_MODEL", "").strip()
        if not model:
            raise HTTPException(
                409, "Set DOCSEARCH_OLLAMA_MODEL to enable local answer generation."
            )
        retrieved = search(request)
        try:
            result = draft_answer(request.query, retrieved["results"], model)
        except AnswerError as error:
            raise HTTPException(502, str(error)) from error
        if retrieved["results"]:
            result["retrieval_ms"] = retrieved["latency_ms"]
        return result
