"""Tests for the rag package. Run from the repo root:   python -m pytest rag/tests -v

They use the OFFLINE embedding model and a temporary ChromaDB folder, so they need no API key and no internet.
"""
import json

import pytest

from helpers.settings import get_settings
from infrastructure.llm.local_embeddings import HashingEmbeddings
from rag import loaders
from rag.chunking import chunk_document
from rag.ingest import run_ingest
from agent.response_node import (collect_sources, collect_unresolved, generate_final_response, make_response_node,
                               normalize_tool_results, SAFETY_NOTE)
from rag.retrieval_tool import get_tool_specs, run_tool, search_hr_documents
from rag.vector_store import HRVectorStore, set_default_store


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setenv("RAG_MIN_SCORE", "0.05")
    get_settings.cache_clear()
    yield
    set_default_store(None)
    get_settings.cache_clear()


def make_store(tmp_path, embedding_id="LOCAL:test"):
    return HRVectorStore(tmp_path / "chroma", "test_collection", HashingEmbeddings(), embedding_id)


@pytest.fixture()
def store(tmp_path):
    s = make_store(tmp_path)
    run_ingest(store=s, fetch=False)
    set_default_store(s)
    return s


# ----------------------------------------------------------------------------- loaders / chunking
def test_clean_pages_removes_headers_footers_and_page_numbers():
    pages = [(i, f"ACME HR Toolkit\nBody text number {i} about retention strategies.\nPage {i}") for i in range(1, 6)]
    cleaned = loaders.clean_pages(pages, is_pdf=True)
    assert len(cleaned) == 5
    for n, text in cleaned:
        assert "ACME HR Toolkit" not in text
        assert f"Page {n}" not in text
        assert f"Body text number {n}" in text


def test_clean_pages_reflows_hard_wrapped_lines_but_keeps_bullets():
    pages = [(1, "This sentence is split\nacross two lines.\n\u2022 First bullet\n\u2022 Second bullet")]
    text = loaders.clean_pages(pages, is_pdf=True)[0][1]
    assert "split across two lines." in text
    assert "\n\u2022 First bullet\n\u2022 Second bullet" in text


def test_chunks_carry_metadata_and_respect_size():
    doc = {"doc_id": "d1", "title": "Title", "publisher": "Pub", "url": "http://x", "doc_type": "policy",
           "origin": "synthetic"}
    pages = [(3, "Retention matters. " * 200)]
    chunks = chunk_document(doc, pages, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 3
    assert all(len(c["text"]) <= 300 for c in chunks)
    assert chunks[0]["metadata"]["page"] == 3 and chunks[0]["metadata"]["url"] == "http://x"
    assert len({c["id"] for c in chunks}) == len(chunks)
    assert chunks[0]["embed_text"].startswith("Title\n")


def test_chunk_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_document({"doc_id": "d", "title": "t", "publisher": "p", "url": "", "doc_type": "policy",
                        "origin": "synthetic"}, [(None, "x" * 500)], chunk_size=100, chunk_overlap=100)


def test_pdf_loading_end_to_end(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    path = tmp_path / "toolkit.pdf"
    c = canvas.Canvas(str(path))
    for p in range(1, 6):
        c.drawString(50, 800, "Toolkit Header")
        c.drawString(50, 700, f"Stay interviews help employers learn why employees stay (page {p}).")
        c.drawString(280, 30, str(p))
        c.showPage()
    c.save()
    pages = loaders.load_document_pages({"path": path})
    assert len(pages) == 5 and "Toolkit Header" not in pages[0][1]
    assert pages[0][0] == 1


def test_every_ingestable_manifest_entry_that_is_local_exists():
    for entry in loaders.load_manifest():
        if entry.get("ingest") and entry.get("origin") == "synthetic":
            assert (loaders.DATA_DIR / entry["file"]).exists(), entry["id"]
        assert entry["id"]


def test_discover_documents_finds_synthetic_samples():
    docs = loaders.discover_documents()
    assert sum(d["origin"] == "synthetic" for d in docs) >= 8


# ----------------------------------------------------------------------------- ingest
def test_ingest_is_repeatable_without_duplicates(tmp_path):
    s = make_store(tmp_path)
    first = run_ingest(store=s, fetch=False)
    second = run_ingest(store=s, fetch=False)
    assert first["chunks_stored"] == second["chunks_stored"] == s.count() > 20


# ----------------------------------------------------------------------------- retrieval tool
def test_search_returns_relevant_cited_passages(store):
    out = search_hr_documents("reduce overtime and heavy workload")
    assert out["status"] == "ok" and out["result_count"] >= 1
    top = out["results"][0]
    assert "overtime" in top["text"].lower()
    assert top["source_title"] and top["origin"] == "synthetic"
    assert out["disclaimer"] and out["note"]
    json.dumps(out)  # must be JSON serialisable


def test_search_respects_top_k_and_diversity(store):
    out = search_hr_documents("training career promotion recognition benefits", top_k=3)
    assert out["result_count"] <= 3
    titles = [r["source_title"] for r in out["results"]]
    assert all(titles.count(t) <= 2 for t in titles)


def test_search_doc_type_filter(store):
    out = search_hr_documents("training budget courses", doc_type="policy", top_k=8)
    assert out["status"] == "ok" and out["results"]
    assert all(r["doc_type"] == "policy" for r in out["results"])


def test_nonsense_query_returns_empty_results_not_weak_matches(store, monkeypatch):
    monkeypatch.setenv("RAG_MIN_SCORE", "0.30")
    get_settings.cache_clear()
    out = search_hr_documents("zzqx wvvk plorp")
    assert out["status"] == "ok" and out["results"] == [] and "message" in out


@pytest.mark.parametrize("bad", ["", "  ", "a", None, 123])
def test_missing_or_vague_query_asks_for_more_info(store, bad):
    out = search_hr_documents(bad)
    assert out["status"] == "needs_more_info" and out["questions_to_ask"]


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": "many"}, {"top_k": True}, {"doc_type": "novel"}])
def test_invalid_arguments_return_error_not_exception(store, kwargs):
    out = search_hr_documents("overtime policy", **kwargs)
    assert out["status"] == "error" and out["error_code"] == "invalid_input"


def test_top_k_is_capped(store):
    assert search_hr_documents("overtime", top_k=500)["result_count"] <= 8


def test_long_query_is_shortened_with_warning(store):
    out = search_hr_documents("overtime " * 200)
    assert out["status"] == "ok" and out["warnings"]


def test_index_not_built_is_a_clean_error(tmp_path):
    set_default_store(make_store(tmp_path))
    out = search_hr_documents("overtime policy")
    assert out["status"] == "error" and out["error_code"] == "index_not_built"


def test_embedding_mismatch_is_detected(store, tmp_path):
    other = HRVectorStore(store.persist_dir, store.collection_name, HashingEmbeddings(), "GOOGLE:other-model")
    set_default_store(other)
    out = search_hr_documents("overtime policy")
    assert out["status"] == "error" and out["error_code"] == "embedding_mismatch"


def test_run_tool_dispatch(store):
    assert run_tool("search_hr_documents", {"query": "stay interview"})["status"] == "ok"
    assert run_tool("nope", {})["error_code"] == "unknown_tool"
    assert run_tool("search_hr_documents", "not a dict")["error_code"] == "invalid_input"
    assert run_tool("search_hr_documents", {"wrong_arg": 1})["error_code"] == "invalid_input"


def test_tool_spec_is_valid_schema():
    spec = get_tool_specs()[0]
    assert spec["name"] == "search_hr_documents"
    assert spec["input_schema"]["required"] == ["query"]
    json.dumps(spec)


# ----------------------------------------------------------------------------- response node
ML_OK = {"tool": "predict_attrition_risk", "status": "ok", "risk_probability": 0.62, "risk_band": "High",
         "confidence": "low", "assumed_defaults": ["StockOptionLevel", "TrainingTimesLastYear"],
         "top_risk_factors": [{"feature": "OverTime", "value": "Yes", "effect_pct_points": 14.0}],
         "top_protective_factors": [], "optional_fields_that_would_help": [{"field": "JobSatisfaction", "question": "How satisfied is the employee?"}]}
RAG_OK = {"tool": "search_hr_documents", "status": "ok", "query": "overtime", "results": [
    {"text": "Regular overtime should be the exception.", "source_title": "Sample Policy A", "publisher": "P",
     "url": "", "page": None, "origin": "synthetic", "doc_type": "policy", "score": 0.7},
    {"text": "Stay interviews help.", "source_title": "UGA Page", "publisher": "UGA",
     "url": "https://example.edu/x", "page": 2, "origin": "external", "doc_type": "guideline", "score": 0.6},
    {"text": "More from A.", "source_title": "Sample Policy A", "publisher": "P", "url": "", "page": None,
     "origin": "synthetic", "doc_type": "policy", "score": 0.5}]}


class FakeLLM:
    def __init__(self, text="Risk is high [1]. Offer a workload review [2].", blocks=False):
        self.text, self.blocks, self.calls = text, blocks, []

    def invoke(self, messages):
        self.calls.append(messages)
        content = [{"type": "text", "text": self.text}] if self.blocks else self.text
        return type("Msg", (), {"content": content})()


class BrokenLLM:
    def invoke(self, messages):
        raise RuntimeError("quota exceeded")


def test_normalize_accepts_all_result_shapes():
    a = normalize_tool_results([RAG_OK])
    b = normalize_tool_results([{"tool": "search_hr_documents", "args": {"query": "x"}, "result": RAG_OK}])
    c = normalize_tool_results({"search_hr_documents": RAG_OK})
    d = normalize_tool_results([json.dumps(RAG_OK)])
    for r in (a, b, c, d):
        assert r[0]["tool"] == "search_hr_documents" and r[0]["result"]["status"] == "ok"
    assert normalize_tool_results(None) == []


def test_sources_are_numbered_deduplicated_and_have_pages():
    sources = collect_sources(normalize_tool_results([RAG_OK]))
    assert [s["title"] for s in sources] == ["Sample Policy A", "UGA Page"]
    assert [s["number"] for s in sources] == [1, 2]
    assert sources[1]["pages"] == [2]


def test_unresolved_items_cover_all_problem_types():
    results = normalize_tool_results([
        {"tool": "predict_attrition_risk", "status": "needs_more_info", "missing_fields": ["JobRole"],
         "questions_to_ask": [{"field": "JobRole", "question": "What is the job role?"}]},
        {"tool": "query_graph", "status": "error", "error_code": "db_down", "message": "Neo4j unreachable"},
        {"tool": "search_hr_documents", "status": "ok", "query": "xyz", "results": []},
        ML_OK,
    ])
    unresolved, follow = collect_unresolved(results, ["Which department?"], iteration_limit_reached=True)
    text = " ".join(unresolved)
    assert "JobRole" in text and "Neo4j unreachable" in text and "xyz" in text
    assert "low confidence" in text and "Which department?" in text and "iteration limit" in text
    assert "What is the job role?" in follow and "How satisfied is the employee?" in follow


def test_final_answer_without_llm_has_all_required_parts():
    out = generate_final_response({"user_query": "q", "tool_results": [ML_OK, RAG_OK]}, llm=None)
    text = out["final_answer"]
    assert "High attrition risk" in text
    assert "Sources:" in text and "[1] Sample Policy A" in text and "[synthetic sample document]" in text
    assert "https://example.edu/x" in text and "(p. 2)" in text
    assert "Unresolved items:" in text and "low confidence" in text
    assert SAFETY_NOTE in text


def test_llm_text_is_wrapped_with_sources_unresolved_and_safety_note():
    llm = FakeLLM()
    out = generate_final_response({"user_query": "q", "tool_results": [RAG_OK]}, llm=llm)
    assert out["answer_body"].startswith("Risk is high [1]")
    assert out["final_answer"].count("Sources:") == 1 and SAFETY_NOTE in out["final_answer"]
    sent = json.dumps(llm.calls[0])
    assert "SOURCES" in sent and "TOOL RESULTS" in sent


def test_llm_list_of_blocks_content_is_supported():
    out = generate_final_response({"tool_results": [RAG_OK]}, llm=FakeLLM(blocks=True))
    assert out["answer_body"].startswith("Risk is high")


def test_broken_llm_falls_back_and_never_raises():
    out = generate_final_response({"tool_results": [ML_OK, RAG_OK]}, llm=BrokenLLM())
    assert "High attrition risk" in out["final_answer"] and SAFETY_NOTE in out["final_answer"]


def test_garbage_state_never_raises():
    for state in ({}, {"tool_results": "nonsense"}, {"tool_results": [1, None, "x"]}, None):
        out = generate_final_response(state, llm=None)
        assert SAFETY_NOTE in out["final_answer"]


def test_node_returns_partial_state_update():
    node = make_response_node(llm=FakeLLM())
    update = node({"user_query": "q", "tool_results": [RAG_OK]})
    assert set(update) >= {"final_answer", "sources", "unresolved_items", "follow_up_questions"}


def test_node_without_llm_flag_uses_fallback():
    node = make_response_node(use_llm=False)
    assert "Sources:" in node({"tool_results": [RAG_OK]})["final_answer"]


# ----------------------------------------------------------------------------- downloader (no real network)
def test_html_to_text_strips_navigation_and_scripts():
    from rag.fetch_sources import _html_to_text
    html = ("<html><head><title>Staff Retention</title><script>var x=1</script></head><body><nav>MENU LINKS</nav>"
            "<main><h1>Stay Interviews</h1><p>" + "Supervisors listen and act. " * 20 + "</p></main>"
            "<footer>Copyright footer</footer></body></html>")
    text = _html_to_text(html)
    assert "Stay Interviews" in text and "Supervisors listen" in text
    assert "MENU LINKS" not in text and "var x" not in text and "Copyright footer" not in text


def test_fetch_failures_are_reported_not_raised(monkeypatch, tmp_path):
    import rag.fetch_sources as fs
    monkeypatch.setattr(fs, "DATA_DIR", tmp_path)

    def boom(*a, **k):
        raise ConnectionError("no internet")
    monkeypatch.setattr(fs.requests, "get", boom)
    status, msg = fs.fetch_one({"id": "x", "url": "http://x", "fetch": "pdf", "file": "external/x.pdf"})
    assert status == "failed" and "no internet" in msg
    assert fs.fetch_one({"id": "y", "url": "", "fetch": "", "file": ""})[0] == "skipped"


def test_fetch_rejects_non_pdf_and_saves_real_pdf(monkeypatch, tmp_path):
    import rag.fetch_sources as fs
    monkeypatch.setattr(fs, "DATA_DIR", tmp_path)

    class Resp:
        def __init__(self, content): self.content, self.text = content, content.decode("latin1")
        def raise_for_status(self): pass
    entry = {"id": "x", "url": "http://x", "fetch": "pdf", "file": "external/x.pdf"}
    monkeypatch.setattr(fs.requests, "get", lambda *a, **k: Resp(b"<html>blocked</html>"))
    assert fs.fetch_one(entry)[0] == "failed"
    monkeypatch.setattr(fs.requests, "get", lambda *a, **k: Resp(b"%PDF-1.4 fake"))
    assert fs.fetch_one(entry)[0] == "downloaded" and (tmp_path / "external/x.pdf").exists()
    assert fs.fetch_one(entry)[0] == "exists"
