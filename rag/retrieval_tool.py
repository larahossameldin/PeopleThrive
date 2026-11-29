"""Agent-facing document retrieval tool (ChromaDB) - Member 2.

    from rag.retrieval_tool import run_tool, get_tool_specs
    run_tool("search_hr_documents", {"query": "reduce overtime burnout", "top_k": 4})

Same contract as the ML tools (ml/prediction_tool.py):
  * takes plain arguments and returns a JSON-serialisable dict,
  * NEVER raises - failures come back as {"status": "error", ...},
  * returns status "needs_more_info" when the query is missing/too vague,
  * returns status "ok" with an empty `results` list when nothing relevant exists (it never forces weak matches),
  * attaches the "decision-support only" disclaimer.
"""
from __future__ import annotations

import json
import sys

from loguru import logger

from .loaders import VALID_DOC_TYPES
from .vector_store import EmbeddingMismatchError, IndexNotBuiltError, get_default_store

TOOL_NAME = "search_hr_documents"
MAX_TOP_K = 8
MAX_QUERY_CHARS = 500
MAX_CHUNKS_PER_SOURCE = 2   # keeps the results diverse instead of 4 passages from the same file

DISCLAIMER = (
    "Guidance excerpts for supportive HR conversations only. Attrition estimates and these documents must NOT "
    "be used to make or justify real employment decisions (hiring, firing, promotion, pay, discipline, "
    "redundancy)."
)
SYNTHETIC_NOTE = (
    "Some passages come from synthetic SAMPLE policies written for this project, not from a real organisation. "
    "Present them as examples, not as official company policy."
)


def _error(code: str, message: str, **extra) -> dict:
    return {"status": "error", "tool": TOOL_NAME, "error_code": code, "message": message,
            **extra, "disclaimer": DISCLAIMER}


def search_hr_documents(query: str, top_k: int | None = None, doc_type: str | None = None) -> dict:
    """Find passages in HR policies, retention guidelines and development documents."""
    try:
        from helpers.settings import get_settings
        settings = get_settings()

        # ---- validate input --------------------------------------------------------------
        if not isinstance(query, str) or len(query.strip()) < 3:
            return {
                "status": "needs_more_info", "tool": TOOL_NAME,
                "message": "A search query is required (what retention / HR topic should be looked up?).",
                "missing_fields": ["query"],
                "questions_to_ask": [{"field": "query",
                                      "question": "Which retention topic should I look up (e.g. overtime, "
                                                  "training, career growth, recognition, stay interviews)?"}],
                "disclaimer": DISCLAIMER,
            }
        warnings: list[str] = []
        query = " ".join(query.split())
        if len(query) > MAX_QUERY_CHARS:
            query = query[:MAX_QUERY_CHARS]
            warnings.append(f"Query was longer than {MAX_QUERY_CHARS} characters and was shortened.")

        if top_k is None:
            top_k = settings.RAG_TOP_K
        if isinstance(top_k, bool) or not isinstance(top_k, (int, float)) or int(top_k) < 1:
            return _error("invalid_input", "top_k must be a whole number between 1 and "
                                           f"{MAX_TOP_K}.")
        top_k = min(int(top_k), MAX_TOP_K)

        if doc_type is not None and doc_type not in VALID_DOC_TYPES:
            return _error("invalid_input", f"Unknown doc_type '{doc_type}'.", allowed_doc_types=VALID_DOC_TYPES)

        # ---- search ----------------------------------------------------------------------
        store = get_default_store()
        hits = store.search(query, n_results=top_k * 3, doc_type=doc_type)

        results, per_source = [], {}
        for hit in hits:
            if hit["score"] < settings.RAG_MIN_SCORE:
                continue
            meta = hit["metadata"]
            if per_source.get(meta["doc_id"], 0) >= MAX_CHUNKS_PER_SOURCE:
                continue
            per_source[meta["doc_id"]] = per_source.get(meta["doc_id"], 0) + 1
            results.append({
                "rank": len(results) + 1,
                "text": hit["text"],
                "source_title": meta["source_title"],
                "publisher": meta["publisher"],
                "url": meta["url"],
                "page": meta["page"] or None,
                "doc_type": meta["doc_type"],
                "origin": meta["origin"],
                "score": hit["score"],
            })
            if len(results) >= top_k:
                break

        sources, seen = [], set()
        for r in results:
            if r["source_title"] not in seen:
                seen.add(r["source_title"])
                sources.append({"title": r["source_title"], "publisher": r["publisher"],
                                "url": r["url"], "origin": r["origin"]})
        out = {
            "status": "ok", "tool": TOOL_NAME, "query": query, "doc_type_filter": doc_type,
            "result_count": len(results), "results": results, "sources": sources,
            "warnings": warnings, "disclaimer": DISCLAIMER,
        }
        if not results:
            out["message"] = ("No sufficiently relevant passages were found. Try rephrasing with different "
                              "keywords or removing the doc_type filter.")
        if any(r["origin"] == "synthetic" for r in results):
            out["note"] = SYNTHETIC_NOTE
        return out

    except IndexNotBuiltError as exc:
        return _error("index_not_built", str(exc))
    except EmbeddingMismatchError as exc:
        return _error("embedding_mismatch", str(exc))
    except Exception as exc:  # noqa: BLE001 - tools must never raise
        logger.exception("search_hr_documents failed")
        return _error("tool_failure", f"{type(exc).__name__}: {exc}")


# ------------------------------------------------------------------------ registry / specs
def get_tool_specs() -> list[dict]:
    """JSON-schema tool description for the LLM decision node (M5)."""
    return [{
        "name": TOOL_NAME,
        "description": (
            "Search the HR knowledge base (retention guidelines, SHRM retention toolkit, stay-interview guidance, "
            "and sample policies on overtime, training, career growth, compensation/recognition, wellbeing, "
            "onboarding and responsible use of predictions). Use it AFTER a risk estimate, to find supportive "
            "actions for the main risk factors (e.g. query 'reducing overtime workload burnout'), or whenever the "
            "user asks about HR policy or retention practices. Write the query from the TOPIC / risk factor, never "
            "include names or employee IDs. Returns passages with source title, URL, page and score; an empty "
            "result means no relevant document exists. Decision support only - never for real employment decisions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic to look up, in plain English (3-500 characters)."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": MAX_TOP_K,
                          "description": "How many passages to return (default 4)."},
                "doc_type": {"type": "string", "enum": VALID_DOC_TYPES,
                             "description": "Optional filter: toolkit, guideline, policy or article."},
            },
            "required": ["query"],
        },
    }]


TOOLS = {TOOL_NAME: search_hr_documents}


def run_tool(name: str, args: dict) -> dict:
    """Single entry point for the LangGraph Tool Node (M6): run_tool(name, args) -> dict."""
    fn = TOOLS.get(name)
    if fn is None:
        return _error("unknown_tool", f"Unknown tool '{name}'. Available: {list(TOOLS)}")
    if not isinstance(args, dict):
        return _error("invalid_input", "Tool arguments must be a dictionary.")
    try:
        return fn(**args)
    except TypeError as exc:
        return _error("invalid_input", f"Bad arguments for {name}: {exc}")


if __name__ == "__main__":  # quick smoke test:  python -m rag.retrieval_tool "reduce overtime"
    q = " ".join(sys.argv[1:]) or "how can we reduce overtime and workload"
    print(json.dumps(search_hr_documents(q), indent=2, ensure_ascii=False))
