"""SQLite storage for original PDFs, extracted content and cached vectors."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
import sqlite3

import numpy as np

SCHEMA = """
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        pdf BLOB NOT NULL,
        pages INTEGER NOT NULL,
        parser TEXT NOT NULL,
        warnings TEXT NOT NULL,
        parsing_ms REAL NOT NULL,
        created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS passages (
        id TEXT PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page INTEGER NOT NULL,
        ordinal INTEGER NOT NULL,
        kind TEXT NOT NULL,
        text TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS figures (
        id INTEGER PRIMARY KEY,
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        page INTEGER NOT NULL,
        name TEXT NOT NULL,
        caption TEXT NOT NULL,
        png BLOB NOT NULL
    );
    CREATE TABLE IF NOT EXISTS embeddings (
        passage_id TEXT NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
        model TEXT NOT NULL,
        dimension INTEGER NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (passage_id, model)
    );
"""


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as database:
            database.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        """Commit a successful operation, or roll it back if anything fails."""
        database = sqlite3.connect(self.path, timeout=30)
        database.row_factory = sqlite3.Row
        database.execute("PRAGMA foreign_keys = ON")
        try:
            with database:
                yield database
        finally:
            database.close()

    def documents(self, model: str) -> list[dict]:
        query = """
            SELECT d.id, d.name, d.pages, d.parser, d.warnings,
                   d.parsing_ms, d.created,
                   (SELECT COUNT(*) FROM passages p
                    WHERE p.document_id = d.id) AS passages,
                   (SELECT COUNT(*) FROM figures f
                    WHERE f.document_id = d.id) AS figures,
                   (SELECT COUNT(*) FROM embeddings e
                    JOIN passages p ON p.id = e.passage_id
                    WHERE p.document_id = d.id AND e.model = ?) AS indexed
            FROM documents d
            ORDER BY d.created, d.name
        """
        with self.connect() as database:
            return [dict(row) for row in database.execute(query, (model,))]

    def document(self, document_id: str):
        with self.connect() as database:
            return database.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()

    def passages(self, document_id: str | None = None) -> list[dict]:
        query = """
            SELECT p.*, d.name AS document
            FROM passages p
            JOIN documents d ON d.id = p.document_id
            WHERE (? IS NULL OR p.document_id = ?)
            ORDER BY d.id, p.page, p.ordinal
        """
        with self.connect() as database:
            rows = database.execute(query, (document_id, document_id))
            return [dict(row) for row in rows]

    def save_document(self, document_id, name, pdf, parsed, passages, elapsed_ms):
        """Save a complete extraction together. A failure keeps the old data."""
        details = (
            len(parsed.pages),
            parsed.parser,
            json.dumps(parsed.warnings),
            elapsed_ms,
        )
        with self.connect() as database:
            exists = database.execute(
                "SELECT id FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if exists:
                self._replace_extraction(database, document_id, details)
            else:
                database.execute(
                    """
                    INSERT INTO documents
                        (id, name, pdf, pages, parser, warnings, parsing_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (document_id, name, pdf, *details),
                )
            database.executemany("INSERT INTO passages VALUES(?,?,?,?,?,?)", passages)
            figure_rows = [
                (document_id, figure.page, figure.name, figure.caption, figure.png)
                for figure in parsed.figures
            ]
            database.executemany(
                """
                INSERT INTO figures(document_id, page, name, caption, png)
                VALUES (?, ?, ?, ?, ?)
                """,
                figure_rows,
            )

    def _replace_extraction(self, database, document_id, details):
        # Cascading deletes clear the old vectors inside the same transaction.
        database.execute("DELETE FROM passages WHERE document_id = ?", (document_id,))
        database.execute("DELETE FROM figures WHERE document_id = ?", (document_id,))
        database.execute(
            """
            UPDATE documents SET pages=?, parser=?, warnings=?, parsing_ms=?
            WHERE id=?
            """,
            (*details, document_id),
        )

    def delete_document(self, document_id: str) -> bool:
        with self.connect() as database:
            result = database.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )
            return result.rowcount > 0

    def figures(self, document_id: str) -> list[dict]:
        query = """
            SELECT id, page, name, caption FROM figures
            WHERE document_id = ? ORDER BY page, id
        """
        with self.connect() as database:
            return [dict(row) for row in database.execute(query, (document_id,))]

    def figure_png(self, figure_id: int):
        with self.connect() as database:
            row = database.execute(
                "SELECT png FROM figures WHERE id = ?", (figure_id,)
            ).fetchone()
        return bytes(row["png"]) if row is not None else None

    def indexed_passage_ids(self, model: str) -> set[str]:
        with self.connect() as database:
            rows = database.execute(
                "SELECT passage_id FROM embeddings WHERE model = ?", (model,)
            )
            return {row["passage_id"] for row in rows}

    def save_embeddings(self, passages, vectors, model: str):
        rows = []
        for passage, vector in zip(passages, vectors, strict=True):
            vector_bytes = np.asarray(vector, dtype=np.float32).tobytes()
            rows.append((passage["id"], model, len(vector), vector_bytes))
        with self.connect() as database:
            database.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES(?,?,?,?)", rows
            )

    def embeddings(self, model: str) -> dict:
        with self.connect() as database:
            rows = database.execute(
                "SELECT passage_id, vector FROM embeddings WHERE model = ?", (model,)
            )
            return {
                row["passage_id"]: np.frombuffer(row["vector"], dtype=np.float32)
                for row in rows
            }
