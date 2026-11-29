"""Thin wrapper around ChromaDB (persistent, cosine similarity).

We compute the embeddings ourselves (Google model, or the offline test model) and hand the
vectors to Chroma, so Chroma never needs its own embedding function.
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Callable

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings
from loguru import logger

from .paths import resolve_repo_path


class IndexNotBuiltError(RuntimeError):
    """The ChromaDB collection does not exist or is empty - run `python -m rag.ingest`."""


class EmbeddingMismatchError(RuntimeError):
    """The index was built with a different embedding model than the one configured now."""


class HRVectorStore:
    def __init__(self, persist_dir: str | Path, collection_name: str, embeddings: Embeddings,
                 embedding_id: str = "unknown"):
        self.persist_dir = resolve_repo_path(persist_dir)
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.embedding_id = embedding_id          # e.g. "GOOGLE:gemini-embedding-001"
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir), settings=ChromaSettings(anonymized_telemetry=False))

    # ------------------------------------------------------------------ build
    def _embed_in_batches(self, texts: list[str], batch_size: int, max_retries: int,
                          sleep: Callable[[float], None]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            for attempt in range(max_retries):
                try:
                    vectors.extend(self.embeddings.embed_documents(batch))
                    break
                except Exception as exc:  # rate limit / network hiccup -> wait and retry
                    if attempt == max_retries - 1:
                        raise
                    wait = 5 * (2 ** attempt)
                    logger.warning(f"Embedding batch failed ({type(exc).__name__}); retry in {wait}s")
                    sleep(wait)
            logger.info(f"Embedded {min(start + batch_size, len(texts))}/{len(texts)} chunks")
        return vectors

    def rebuild(self, chunks: list[dict], batch_size: int = 32, max_retries: int = 5,
                sleep: Callable[[float], None] = time.sleep) -> int:
        """Delete the collection and store all chunks again (safe to run many times)."""
        if not chunks:
            raise ValueError("No chunks to store.")
        vectors = self._embed_in_batches([c["embed_text"] for c in chunks], batch_size, max_retries, sleep)
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:  # collection did not exist yet
            pass
        col = self._client.create_collection(
            self.collection_name,
            metadata={"hnsw:space": "cosine", "embedding_id": self.embedding_id},
        )
        for start in range(0, len(chunks), 500):
            part = chunks[start:start + 500]
            col.add(
                ids=[c["id"] for c in part],
                documents=[c["text"] for c in part],
                metadatas=[c["metadata"] for c in part],
                embeddings=vectors[start:start + 500],
            )
        return col.count()

    # ------------------------------------------------------------------ read
    def _get_collection(self):
        try:
            col = self._client.get_collection(self.collection_name)
        except Exception as exc:
            raise IndexNotBuiltError(
                f"ChromaDB collection '{self.collection_name}' not found at {self.persist_dir}. "
                f"Build it with: python -m rag.ingest") from exc
        stored = (col.metadata or {}).get("embedding_id")
        if stored and stored != self.embedding_id:
            raise EmbeddingMismatchError(
                f"The index was built with '{stored}' but the current setting is '{self.embedding_id}'. "
                f"Re-run: python -m rag.ingest")
        return col

    def count(self) -> int:
        try:
            return self._get_collection().count()
        except IndexNotBuiltError:
            return 0

    def search(self, query: str, n_results: int = 10, doc_type: str | None = None) -> list[dict]:
        """Return passages sorted by similarity. score = cosine similarity (higher = better)."""
        col = self._get_collection()
        total = col.count()
        if total == 0:
            raise IndexNotBuiltError("The ChromaDB collection is empty. Build it with: python -m rag.ingest")
        vector = self.embeddings.embed_query(query)
        res = col.query(
            query_embeddings=[vector],
            n_results=max(1, min(n_results, total)),
            where={"doc_type": doc_type} if doc_type else None,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"text": text, "metadata": meta, "score": round(1.0 - float(dist), 4)})
        return hits


# ---------------------------------------------------------------------- default (settings-based) store
@lru_cache(maxsize=1)
def _build_default_store() -> HRVectorStore:
    from helpers.settings import get_settings
    from infrastructure.llm.LLMFactory import LLMProviderFactory

    s = get_settings()
    return HRVectorStore(
        persist_dir=s.CHROMA_PERSIST_DIR,
        collection_name=s.CHROMA_COLLECTION_NAME,
        embeddings=LLMProviderFactory(s).create_embedding_model(),
        embedding_id=f"{s.EMBEDDING_PROVIDER}:{s.EMBEDDING_MODEL_NAME}",
    )


_override: HRVectorStore | None = None


def get_default_store() -> HRVectorStore:
    return _override or _build_default_store()


def set_default_store(store: HRVectorStore | None) -> None:
    """Used by tests to plug in a temporary store (pass None to go back to the settings-based one)."""
    global _override
    _override = store
