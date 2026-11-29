"""Import PDFs, prepare embeddings and search passages.

Start with SearchService.ingest, index and search. Database queries live in
store.py. Helpers below the class cover passage IDs and ranking details.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
from threading import RLock
from time import perf_counter

import numpy as np

from .embeddings import Embedder
from .parsing import PARSER_NAME, PIPELINE_VERSION, chunk_text, parse_pdf
from .store import Store

BATCH_SIZE = 32
STOP_WORDS = set(
    (
        "a an the is are was were be to of in on at for and or "
        "with i my me can do does how what"
    ).split()
)


class SearchService:
    def __init__(self, store: Store, embedder: Embedder):
        self.store = store
        self.embedder = embedder
        self.lock = RLock()

    def documents(self) -> list[dict]:
        documents = self.store.documents(self.embedder.key)
        for document in documents:
            document["warnings"] = json.loads(document["warnings"])
            document["needs_reprocessing"] = document["parser"] != PARSER_NAME
        return documents

    def ingest(self, data: bytes, name: str) -> dict:
        """Parse a PDF, then save its passages and figures in one transaction."""
        with self.lock:
            document_id = hashlib.sha256(data).hexdigest()
            existing = self._find_document(document_id)
            if existing and not existing["needs_reprocessing"]:
                return {"document": existing, "duplicate": True, "reprocessed": False}

            started = perf_counter()
            parsed = parse_pdf(data)
            passages = _passage_rows(document_id, parsed.pages)
            elapsed_ms = (perf_counter() - started) * 1000
            self.store.save_document(
                document_id, name, data, parsed, passages, elapsed_ms
            )

            return {
                "document": self._find_document(document_id),
                "duplicate": False,
                "reprocessed": existing is not None,
            }

    def index(self) -> dict:
        """Encode only passages that do not already have a cached embedding."""
        with self.lock:
            started = perf_counter()
            reprocessed = self.ensure_ocr_documents()
            passages = self.store.passages()
            indexed_ids = self.store.indexed_passage_ids(self.embedder.key)
            missing = [
                passage for passage in passages if passage["id"] not in indexed_ids
            ]

            for offset in range(0, len(missing), BATCH_SIZE):
                batch = missing[offset : offset + BATCH_SIZE]
                vectors = self.embedder.encode([passage["text"] for passage in batch])
                self.store.save_embeddings(batch, vectors, self.embedder.key)

            return {
                "added": len(missing),
                "total": len(passages),
                "reprocessed": reprocessed,
                "indexing_ms": (perf_counter() - started) * 1000,
            }

    def search(
        self, query: str, method: str, k: int = 5, document_id: str | None = None
    ) -> dict:
        """Score the selected passages and return the highest-ranked sources."""
        with self.lock:
            started = perf_counter()
            query = query.strip()
            self._validate_search(query, method, document_id)
            passages = self.store.passages(document_id)

            if method == "semantic" and passages:
                scores = self._semantic_scores(query, passages)
            else:
                scores = bm25_scores(query, [passage["text"] for passage in passages])

            return {
                "query": query,
                "method": method,
                "results": _rank_results(passages, scores, method, k),
                "latency_ms": (perf_counter() - started) * 1000,
                "searched_passages": len(passages),
                "model": self.embedder.model_id if method == "semantic" else None,
            }

    def ensure_ocr_documents(self) -> int:
        """Reprocess older imports from their stored original PDFs."""
        with self.lock:
            outdated = [
                document
                for document in self.documents()
                if document["needs_reprocessing"]
            ]
            for document in outdated:
                original = self.store.document(document["id"])
                self.ingest(bytes(original["pdf"]), document["name"])
            return len(outdated)

    def delete(self, document_id: str) -> bool:
        with self.lock:
            return self.store.delete_document(document_id)

    def _find_document(self, document_id: str):
        return next(
            (
                document
                for document in self.documents()
                if document["id"] == document_id
            ),
            None,
        )

    def _validate_search(self, query, method, document_id):
        if not query:
            raise ValueError("Enter a search question.")
        if method not in {"bm25", "semantic"}:
            raise ValueError("Unknown search method.")
        for document in self.documents():
            selected = document_id is None or document["id"] == document_id
            if selected and document["needs_reprocessing"]:
                raise LookupError(
                    "Update documents with OCR before searching this collection."
                )

    def _semantic_scores(self, query, passages):
        cached_vectors = self.store.embeddings(self.embedder.key)
        if any(passage["id"] not in cached_vectors for passage in passages):
            raise LookupError(
                "Prepare semantic search to index the newly added documents."
            )
        query_vector = self.embedder.encode([query], query=True)[0]
        passage_vectors = np.stack(
            [cached_vectors[passage["id"]] for passage in passages]
        )
        # Normalized vectors make the dot product equal to cosine similarity.
        return passage_vectors @ query_vector


def _passage_rows(document_id, pages) -> list[tuple]:
    rows = []
    for page in pages:
        ordinal = 0
        blocks = [("text", page.text)] + [("table", table) for table in page.tables]
        for kind, block in blocks:
            for text in chunk_text(block):
                passage_id = f"{document_id}:{PIPELINE_VERSION}:p{page.page}:c{ordinal}"
                rows.append((passage_id, document_id, page.page, ordinal, kind, text))
                ordinal += 1
    return rows


def _rank_results(passages, scores, method, limit) -> list[dict]:
    # Stable sorting keeps source order when two scores are equal.
    indices = sorted(range(len(passages)), key=lambda index: -float(scores[index]))
    if method == "bm25":
        indices = [index for index in indices if scores[index] > 0]

    results = []
    for rank, index in enumerate(indices[:limit], start=1):
        results.append({**passages[index], "score": float(scores[index]), "rank": rank})
    return results


def tokenize(text: str) -> list[str]:
    words = re.findall(r"\w+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def bm25_scores(query: str, texts: list[str]) -> np.ndarray:
    """Score matching words with BM25 using k1=1.5 and b=0.75."""
    term_counts = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(counts.values()) for counts in term_counts]
    average_length = sum(lengths) / len(texts) if texts else 0
    scores = np.zeros(len(texts), dtype=np.float32)
    if not average_length:
        return scores

    for term in set(tokenize(query)):
        documents_with_term = sum(term in counts for counts in term_counts)
        # Lucene's positive smoothed IDF gives rare terms more weight.
        inverse_frequency = math.log(
            1 + (len(texts) - documents_with_term + 0.5) / (documents_with_term + 0.5)
        )
        for index, counts in enumerate(term_counts):
            term_frequency = counts[term]
            if not term_frequency:
                continue
            length_adjustment = 0.25 + 0.75 * lengths[index] / average_length
            numerator = inverse_frequency * term_frequency * 2.5
            denominator = term_frequency + 1.5 * length_adjustment
            scores[index] += numerator / denominator
    return scores
