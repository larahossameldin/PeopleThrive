"""Build the ChromaDB knowledge base:  documents -> clean -> chunk -> embed -> store.

    python -m rag.ingest                 # download missing public docs, then build the index
    python -m rag.ingest --offline       # do not download anything (use files already on disk)

Safe to run many times: the collection is rebuilt from scratch each time (no duplicates).
Embeddings use the provider in .env (EMBEDDING_PROVIDER=GOOGLE needs GOOGLE_API_KEY).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

from loguru import logger

from .chunking import chunk_document
from .fetch_sources import fetch_all
from .loaders import discover_documents, load_document_pages
from .vector_store import HRVectorStore, get_default_store


def build_chunks(chunk_size: int, chunk_overlap: int) -> tuple[list[dict], list[dict]]:
    docs = discover_documents()
    chunks: list[dict] = []
    for doc in docs:
        try:
            pages = load_document_pages(doc)
            doc_chunks = chunk_document(doc, pages, chunk_size, chunk_overlap)
        except Exception as exc:  # noqa: BLE001 - one broken file must not stop the others
            logger.error(f"Skipping '{doc['doc_id']}' ({doc['path'].name}): {type(exc).__name__}: {exc}")
            continue
        logger.info(f"{doc['doc_id']}: {len(pages)} page(s) -> {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)
    return docs, chunks


def run_ingest(store: HRVectorStore | None = None, chunk_size: int | None = None,
               chunk_overlap: int | None = None, fetch: bool = True) -> dict:
    from helpers.settings import get_settings
    settings = get_settings()
    chunk_size = chunk_size or settings.RAG_CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.RAG_CHUNK_OVERLAP

    if fetch:
        fetch_all()
    docs, chunks = build_chunks(chunk_size, chunk_overlap)
    if not chunks:
        raise RuntimeError("No documents found to ingest. Check rag/data/sources.json and rag/data/*/")

    store = store or get_default_store()
    stored = store.rebuild(chunks)

    by_origin = Counter(c["metadata"]["origin"] for c in chunks)
    summary = {
        "documents": len(docs),
        "chunks_stored": stored,
        "avg_chunk_chars": round(sum(len(c["text"]) for c in chunks) / len(chunks)),
        "chunks_by_origin": dict(by_origin),
        "embedding_id": store.embedding_id,
        "persist_dir": str(store.persist_dir),
    }
    logger.info(f"Done: {summary}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="do not download documents")
    args = parser.parse_args(argv)
    from utils.logging import configure_logging
    from helpers.settings import get_settings
    configure_logging(get_settings().LOG_LEVEL)
    try:
        run_ingest(fetch=not args.offline)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Ingestion failed: {type(exc).__name__}: {exc}")
        if "API key" in str(exc) or "api_key" in str(exc).lower() or "credentials" in str(exc).lower():
            logger.error("Check GOOGLE_API_KEY in your .env file (copy .env.example to .env).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
