"""Load MiniLM when needed and turn text into normalized vectors."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class EmbeddingError(RuntimeError):
    pass


class Embedder:
    def __init__(
        self,
        cache: Path,
        model: str = DEFAULT_MODEL,
        device: str = "cpu",
        revision: str | None = None,
    ):
        self.cache = cache
        self.model_id = model
        self.device = device
        self.revision = revision or (
            DEFAULT_REVISION if model == DEFAULT_MODEL else "main"
        )
        self.key = model + ":" + self.revision + ":normalized-window-mean-v1"
        self._model = None
        self._lock = Lock()

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        """Return one vector per input, including inputs longer than the model limit."""
        with self._lock:
            try:
                model = self._load_model()
                windows, groups = _text_windows(texts, model)
                encode = model.encode_query if query else model.encode_document
                vectors = encode(
                    windows,
                    batch_size=32,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                return _combine_windows(vectors, groups)
            except Exception as error:
                raise EmbeddingError(
                    "The embedding model could not run. Check model-download access "
                    "and installed dependencies. Keyword search remains available."
                ) from error

    def _load_model(self):
        if self._model is None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_id,
                device=self.device,
                cache_folder=str(self.cache),
                revision=self.revision,
                trust_remote_code=False,
            )
        return self._model


def _text_windows(texts, model):
    """Split long inputs so the encoder does not silently discard their endings."""
    special_tokens = model.tokenizer.num_special_tokens_to_add(pair=False)
    token_limit = model.max_seq_length - special_tokens
    windows = []
    groups = []
    for text in texts:
        tokens = model.tokenizer.encode(text, add_special_tokens=False)
        start = len(windows)
        if len(tokens) <= token_limit:
            windows.append(text)
        else:
            for offset in range(0, len(tokens), token_limit):
                window = tokens[offset : offset + token_limit]
                windows.append(model.tokenizer.decode(window))
        groups.append((start, len(windows)))
    return windows, groups


def _combine_windows(vectors, groups):
    # Average each input's windows, then normalize the resulting vector.
    pooled = np.array(
        [vectors[start:end].mean(axis=0) for start, end in groups],
        dtype=np.float32,
    )
    lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / np.maximum(lengths, 1e-12)


def configured_embedder(data_dir: Path) -> Embedder:
    cache = Path(os.environ.get("DOCSEARCH_MODEL_CACHE", str(data_dir / "models")))
    return Embedder(
        cache,
        model=os.environ.get("DOCSEARCH_EMBEDDING_MODEL", DEFAULT_MODEL),
        device=os.environ.get("DOCSEARCH_DEVICE", "cpu"),
        revision=os.environ.get("DOCSEARCH_EMBEDDING_REVISION"),
    )
