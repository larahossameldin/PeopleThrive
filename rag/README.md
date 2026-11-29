# `rag/` - Search and Answers (Member 2)

Gives the **Employee Attrition HR Assistant** its document knowledge (ChromaDB) and writes the **final answer**
(with sources and unresolved items).

> **Safety:** everything here is decision support only. Nothing may be used for hiring, firing, promotion, pay,
> discipline or any real employment decision. Every tool result and every final answer carries this reminder.

## Quick start (from the repo root)

```bash
pip install -r requirements.txt
cp .env.example .env                  # then put your GOOGLE_API_KEY inside .env
python -m rag.ingest                  # downloads the public docs, builds the ChromaDB index (once)
python -m rag.retrieval_tool "how can we reduce overtime"     # try the tool
python -m rag.evaluate_retrieval      # 15 test questions -> rag/notebooks/retrieval_eval_results.md
python -m pytest rag/tests -v         # 40 automated tests (offline, no API key needed)
```

## Structure

```
rag/
├── data/
│   ├── sources.json           list of all documents (title, publisher, URL, type)
│   ├── external/              public docs, downloaded by fetch_sources (git-ignored)
│   └── synthetic/             8 SAMPLE policies written for this project (committed)
├── paths.py                   folder locations
├── loaders.py                 find, read (PDF/txt/md) and clean documents
├── chunking.py                split into ~900-char chunks with metadata
├── vector_store.py            ChromaDB wrapper (cosine, persistent, retry on embedding errors)
├── fetch_sources.py           download the public documents
├── ingest.py                  documents -> clean -> chunk -> embed -> ChromaDB
├── retrieval_tool.py          the agent tool `search_hr_documents` + tool spec + run_tool
├── response_node.py           the final response node
├── evaluate_retrieval.py      retrieval quality check (writes a markdown table)
├── notebooks/figures/rag_pipeline.png    pipeline diagram
└── tests/test_rag.py          pytest suite
```

## Knowledge base

| Document | Origin |
|---|---|
| SHRM Toolkit: Managing for Employee Retention (PDF) | public, downloaded |
| UGA Student Affairs: Staff Retention / Stay Interviews | public, downloaded |
| 8 sample policies/guides (overtime & flexible work, training, career, compensation & benefits, wellbeing, stay conversations, onboarding, responsible use of predictions) | **synthetic**, written for this project |

The SHRM *hub* page is listed in `sources.json` as reference only: SHRM articles are metered/member-only, so they are
not scraped. To add any other document, just drop a `.pdf`, `.txt` or `.md` into `rag/data/external/` and run
`python -m rag.ingest` again.

Synthetic documents are always labelled as such (`origin: "synthetic"`) in tool results and in the final answer.

## The tool: `search_hr_documents(query, top_k=4, doc_type=None)`

```python
from rag import run_tool, get_tool_specs
run_tool("search_hr_documents", {"query": "reduce overtime burnout", "top_k": 4})
```

Same contract as the ML tools: plain dict in/out, **never raises**, always includes a `disclaimer`.

| status | meaning |
|---|---|
| `ok` | `results` = passages with `text, source_title, publisher, url, page, doc_type, origin, score`. An empty list means nothing relevant was found (weak matches are never forced) |
| `needs_more_info` | query missing or too short; `questions_to_ask` says what to ask |
| `error` | `error_code`: `invalid_input`, `index_not_built`, `embedding_mismatch`, `unknown_tool`, `tool_failure` |

Results are limited to 2 passages per document so the agent gets diverse sources. `doc_type` is one of
`toolkit`, `guideline`, `policy`, `article`.

## The final response node

```python
from rag.response_node import make_response_node
graph.add_node("final_response", make_response_node())     # node(state) -> partial state update
```

Reads from the state (all optional): `user_query`, `tool_results` (list of tool outputs, any of the shapes in
`normalize_tool_results`), `pending_questions`, `iteration_limit_reached`.
Writes: `final_answer`, `answer_body`, `sources`, `unresolved_items`, `follow_up_questions`.

`final_answer` = LLM explanation (only from tool results, cites `[1]`, `[2]`) + **Sources** + **Unresolved items** +
**Safety note**. The last three are built by code, so they cannot be skipped. If the LLM fails or has no key, a
deterministic fallback text is used. If the graph uses other state names, change `adapt_state()` (one place).

Unresolved items are generated automatically for: missing information (`needs_more_info`), failed tools, document
searches with no result, low-confidence risk estimates, unanswered follow-up questions, and the iteration limit.

## Settings (`.env`, all have defaults)

`EMBEDDING_PROVIDER` (`GOOGLE`; `LOCAL` = offline test embeddings), `EMBEDDING_MODEL_NAME`, `CHROMA_PERSIST_DIR`,
`CHROMA_COLLECTION_NAME`, `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`, `RAG_TOP_K`, `RAG_MIN_SCORE`.

If you change the embedding model, run `python -m rag.ingest` again (the tool detects a mismatch and says so).
`RAG_MIN_SCORE` (cosine similarity, default 0.30) can be raised if irrelevant passages show up, or lowered if good
ones are dropped - `python -m rag.evaluate_retrieval` shows the scores.
