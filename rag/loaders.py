"""Find, read and clean the documents that go into ChromaDB.

Documents come from two places:
  * rag/data/sources.json   - the official list (title, publisher, URL, type...)
  * any extra .pdf/.txt/.md file dropped into rag/data/external/ or rag/data/synthetic/
    (picked up automatically, so adding a document never requires code changes)
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from loguru import logger

from .paths import DATA_DIR, EXTERNAL_DIR, SOURCES_JSON, SYNTHETIC_DIR

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
VALID_DOC_TYPES = ["toolkit", "guideline", "policy", "article"]

_PAGE_NUMBER_LINE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_LIST_ITEM = re.compile(r"^\s*([\u2022\u25cf\u25aa\-\*]|\d{1,2}[.)])\s+")


# ----------------------------------------------------------------------------- manifest
def load_manifest(path: Path = SOURCES_JSON) -> list[dict]:
    """Read sources.json. Returns [] (with a warning) if it is missing or broken."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data["sources"] if isinstance(data, dict) else data
    except FileNotFoundError:
        logger.warning(f"{path} not found - only files found in the data folders will be used.")
    except (json.JSONDecodeError, KeyError) as exc:
        logger.error(f"Could not parse {path}: {exc}")
    return []


def _title_from_filename(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip().title()


def discover_documents(manifest: list[dict] | None = None) -> list[dict]:
    """Return one dict per document that exists on disk (manifest first, then extra files)."""
    manifest = load_manifest() if manifest is None else manifest
    docs: list[dict] = []
    seen_files: set[Path] = set()

    for entry in manifest:
        if not entry.get("ingest", True) or not entry.get("file"):
            continue
        file_path = DATA_DIR / entry["file"]
        if not file_path.exists():
            logger.warning(f"Skipping '{entry.get('id')}': file {entry['file']} is not on disk yet "
                           f"(run `python -m rag.fetch_sources` or save it manually).")
            continue
        seen_files.add(file_path.resolve())
        docs.append({
            "doc_id": entry["id"],
            "title": entry.get("title", _title_from_filename(file_path)),
            "publisher": entry.get("publisher", "Unknown"),
            "url": entry.get("url", ""),
            "doc_type": entry.get("doc_type", "guideline"),
            "origin": entry.get("origin", "external"),
            "path": file_path,
        })

    for folder, origin in ((EXTERNAL_DIR, "external"), (SYNTHETIC_DIR, "synthetic")):
        if not folder.exists():
            continue
        for file_path in sorted(folder.iterdir()):
            if file_path.suffix.lower() not in SUPPORTED_SUFFIXES or file_path.resolve() in seen_files:
                continue
            docs.append({
                "doc_id": re.sub(r"[^a-z0-9]+", "_", file_path.stem.lower()).strip("_"),
                "title": _title_from_filename(file_path),
                "publisher": "Unknown" if origin == "external" else "PeopleThrive project (synthetic)",
                "url": "",
                "doc_type": "guideline",
                "origin": origin,
                "path": file_path,
            })
    return docs


# ----------------------------------------------------------------------------- reading
def read_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return [(page_number_or_None, raw_text), ...]."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        return [(None, path.read_text(encoding="utf-8-sig", errors="replace"))]
    raise ValueError(f"Unsupported file type: {path.name}")


# ----------------------------------------------------------------------------- cleaning
def _norm_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _reflow(text: str) -> str:
    """Join hard-wrapped PDF lines into paragraphs but keep bullets and blank lines."""
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)       # re-join words split by a hyphen at a line end
    out: list[str] = []
    for raw in text.split("\n"):
        line = _norm_line(raw)
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        if not out or out[-1] == "" or _LIST_ITEM.match(line):
            out.append(line)
        else:
            out[-1] = f"{out[-1]} {line}"
    return "\n".join(out).strip()


def clean_pages(pages: list[tuple[int | None, str]], *, is_pdf: bool) -> list[tuple[int | None, str]]:
    """Remove repeated headers/footers and page numbers (PDF) and normalise whitespace."""
    repeated: set[str] = set()
    edge_lines = 2   # headers/footers live in the first / last few lines of a page
    if is_pdf and len(pages) >= 4:
        counts: Counter[str] = Counter()
        for _, text in pages:
            lines = [_norm_line(l) for l in text.splitlines() if _norm_line(l)]
            counts.update(set(lines[:edge_lines] + lines[-edge_lines:]))
        threshold = max(3, int(0.4 * len(pages)))
        repeated = {l for l, c in counts.items() if c >= threshold and len(l) < 120}

    cleaned: list[tuple[int | None, str]] = []
    for number, text in pages:
        lines = []
        for line in text.replace("\r\n", "\n").split("\n"):
            norm = _norm_line(line)
            if is_pdf and (norm in repeated or _PAGE_NUMBER_LINE.match(norm)):
                continue
            lines.append(line)
        body = "\n".join(lines)
        body = _reflow(body) if is_pdf else re.sub(r"\n{3,}", "\n\n", body).strip()
        body = re.sub(r"[ \t]+", " ", body)
        if body:
            cleaned.append((number, body))
    return cleaned


def load_document_pages(doc: dict) -> list[tuple[int | None, str]]:
    path: Path = doc["path"]
    return clean_pages(read_pages(path), is_pdf=path.suffix.lower() == ".pdf")
