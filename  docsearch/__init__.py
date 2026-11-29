"""PDF parsing, persistent passage retrieval, and experiment tools."""

import os
from pathlib import Path

# Establish the local cache before PDF/transformer libraries import Hub settings.
os.environ.setdefault(
    "HF_HOME",
    str(Path(os.environ.get("DOCSEARCH_DATA_DIR", "data")).resolve() / "models"),
)
