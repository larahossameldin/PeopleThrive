
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = REPO_ROOT / "rag"
DATA_DIR = RAG_DIR / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"   
EXTERNAL_DIR = DATA_DIR / "external"     
SOURCES_JSON = DATA_DIR / "sources.json"


def resolve_repo_path(path: str | Path) -> Path:
    """Relative paths are resolved from the repo root, so it works from any working directory."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p
