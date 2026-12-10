"""Final response node (Member 2): turns all tool results into the answer the user sees.

The answer always ends with three parts that are built by CODE (not by the LLM), so they can never be skipped:
    Sources            - numbered list of the documents that were actually retrieved
    Unresolved items   - missing information, failed tools, questions with no document support, stop reasons
    Safety note        - predictions are decision support only, never for employment decisions
The LLM only writes the short explanation above them, and only from the tool results it is given.
If the LLM is unavailable or fails, a deterministic fallback explanation is used (the node never raises).

How to plug it into LangGraph (M4):
    from rag.response_node import make_response_node
    graph.add_node("final_response", make_response_node())      # returns a partial state update

State keys it reads (all optional; rename them in `adapt_state` if the graph uses different names):
    user_query / question            the user's request (str)
    tool_results                     list of tool outputs. Each item can be the raw result dict (it has a "tool"
                                     key), or {"tool": name, "args": {...}, "result": {...}}, or a dict name -> result
    pending_questions                follow-up questions already asked to the user (list[str])
    iteration_limit_reached (bool) / stop_reason == "iteration_limit"   -> reported as unresolved
State keys it writes:
    final_answer, sources, unresolved_items, follow_up_questions
"""
from __future__ import annotations

import json
import re
from typing import Any

from loguru import logger

RAG_TOOL = "search_hr_documents"

SAFETY_NOTE = (
    "Safety note: any attrition-risk estimate is decision support only. It must NOT be used to make or justify "
    "real employment decisions (hiring, firing, promotion, pay, discipline, redundancy). Use it only to start "
    "supportive conversations and to point to employee support options."
)

SYSTEM_PROMPT = """You are the final-response writer of an HR support assistant that estimates employee attrition risk and finds retention resources.

RULES
1. Use ONLY the information in TOOL RESULTS below. Never invent numbers, policies, quotes or sources.
2. When you use a document passage, cite it with its source number like [1] or [2]. Only use numbers from SOURCES.
3. Passages marked origin=synthetic are SAMPLE policies written for a student project: call them "sample policy", never "official policy".
4. If a risk estimate exists, state the risk band and probability, the main risk and protective factors, and whether it is low confidence. Say it is an estimate from a statistical model.
5. If what-if or lever results exist, explain how the model's estimate changes and remind the reader these are statistical associations, not guarantees.
6. Suggest supportive options only (workload review, training, career conversation, flexible work, recognition...). NEVER recommend or imply any employment decision (firing, demotion, discipline, denying promotion/pay/training).
7. If something is missing or failed, say so briefly in the text. The UNRESOLVED ITEMS list is added automatically after your text.
8. Write 100-250 words of plain, friendly English. Short paragraphs or a few bullets. Do NOT write a sources list, an unresolved list or a disclaimer - they are added automatically.
9. The assistant_message field contains the previous agent's final response
   or refusal, if one was generated.

10. If assistant_message contains a refusal, preserve that refusal.
    Do not replace it with a generic insufficient-information response.

11. If there are no tool results but assistant_message contains a direct
    answer or refusal, use it as the basis of your response.

12. Do not interpret an assistant_message as evidence that a tool was
    executed. Only TOOL RESULTS establish that.
"""


# ----------------------------------------------------------------------------- input handling
def _as_dict(x: Any) -> dict | None:
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            v = json.loads(x)
            return v if isinstance(v, dict) else None
        except ValueError:
            return None
    return None


def normalize_tool_results(raw: Any) -> list[dict]:
    """Return [{"tool": str, "args": dict, "result": dict}] whatever shape the graph state uses."""
    items: list[dict] = []
    if isinstance(raw, dict):
        raw = [{"tool": k, "result": v} for k, v in raw.items()]
    for item in raw or []:
        d = _as_dict(item)
        if d is None:
            continue
        inner = None
        for key in ("result", "output", "content"):
            if key in d and _as_dict(d[key]) is not None:
                inner = _as_dict(d[key])
                break
        result = inner if inner is not None else d
        tool = d.get("tool") or d.get("tool_name") or d.get("name") or result.get("tool") or "unknown_tool"
        items.append({"tool": str(tool), "args": _as_dict(d.get("args")) or {}, "result": result})
    return items


def adapt_state(state: dict) -> dict:
    """Single place that maps graph-state names to what this node needs."""
    return {
        "query": state.get("user_query") or state.get("question") or state.get("query") or "",
        "results": normalize_tool_results(state.get("tool_results")),
        "pending_questions": [q for q in (state.get("pending_questions") or []) if isinstance(q, str)],
        "iteration_limit_reached": bool(state.get("iteration_limit_reached")
                                        or state.get("stop_reason") == "iteration_limit"),
        "assistant_message": state.get("assistant_message") or "",
        "next_action": state.get("next_action"),
    }


# ----------------------------------------------------------------------------- sources
def collect_sources(results: list[dict]) -> list[dict]:
    """Numbered, de-duplicated list of the documents that were really retrieved."""
    sources: list[dict] = []
    index: dict[tuple, dict] = {}

    def add(title: str, url: str, publisher: str, origin: str, page: int | None):
        key = (title, url)
        if key not in index:
            index[key] = {"number": len(sources) + 1, "title": title, "url": url,
                          "publisher": publisher, "origin": origin, "pages": []}
            sources.append(index[key])
        if page and page not in index[key]["pages"]:
            index[key]["pages"].append(page)

    for item in results:
        res = item["result"]
        if res.get("status") != "ok":
            continue
        if item["tool"] == RAG_TOOL:
            for r in res.get("results", []):
                add(r.get("source_title", "Untitled"), r.get("url", ""), r.get("publisher", ""),
                    r.get("origin", "external"), r.get("page"))
        else:  # other tools (e.g. the knowledge graph) may expose a generic "sources" list
            for s in res.get("sources", []) if isinstance(res.get("sources"), list) else []:
                if isinstance(s, dict) and s.get("title"):
                    add(s["title"], s.get("url", ""), s.get("publisher", ""), s.get("origin", "external"), None)
    for s in sources:
        s["pages"].sort()
    return sources


# ----------------------------------------------------------------------------- unresolved items
def collect_unresolved(results: list[dict], pending_questions: list[str] | None = None,
                       iteration_limit_reached: bool = False) -> tuple[list[str], list[str]]:
    """Returns (unresolved_items, follow_up_questions)."""
    unresolved: list[str] = []
    follow_ups: list[str] = []

    for item in results:
        tool, res = item["tool"], item["result"]
        status = res.get("status", "unknown")

        if status == "needs_more_info":
            fields = res.get("missing_fields") or []
            unresolved.append(f"{tool}: more information is needed" + (f" ({', '.join(map(str, fields))})." if fields else "."))
            for q in res.get("questions_to_ask", []) or []:
                text = q.get("question") if isinstance(q, dict) else str(q)
                if text:
                    follow_ups.append(text)
        elif status == "error":
            unresolved.append(f"{tool}: the tool failed ({res.get('error_code', 'error')}): "
                              f"{res.get('message', 'no details')}")
        elif status != "ok":
            unresolved.append(f"{tool}: returned status '{status}'" +
                              (f": {res.get('message')}" if res.get("message") else "."))
        else:
            if tool == RAG_TOOL and not res.get("results"):
                unresolved.append(f"No supporting document passage was found for the query "
                                  f"'{res.get('query', '')}'. This part is answered without document support.")
            if res.get("confidence") == "low":
                assumed = list(res.get("assumed_defaults") or [])[:6]
                unresolved.append(f"{tool}: the risk estimate has low confidence because many fields were "
                                f"assumed ({', '.join(map(str, assumed)) or 'several'}).")
            for q in res.get("optional_fields_that_would_help", []) or []:
                text = q.get("question") if isinstance(q, dict) else str(q)
                if text and len(follow_ups) < 5:
                    follow_ups.append(text)

    for q in pending_questions or []:
        unresolved.append(f"Question still waiting for an answer: {q}")
        follow_ups.append(q)
    if iteration_limit_reached:
        unresolved.append("The assistant stopped at its iteration limit, so some steps may be incomplete.")

    def dedupe(xs: list[str]) -> list[str]:
        return list(dict.fromkeys(xs))
    return dedupe(unresolved), dedupe(follow_ups)[:6]


# ----------------------------------------------------------------------------- text pieces
def _source_label(s: dict) -> str:
    parts = [f"[{s['number']}] {s['title']}"]
    if s.get("publisher"):
        parts.append(f"- {s['publisher']}")
    if s["pages"]:
        parts.append(f"(p. {', '.join(map(str, s['pages']))})")
    if s.get("url"):
        parts.append(f"<{s['url']}>")
    if s.get("origin") == "synthetic":
        parts.append("[synthetic sample document]")
    return " ".join(parts)


def format_final_answer(body: str, sources: list[dict], unresolved: list[str]) -> str:
    src = "\n".join(_source_label(s) for s in sources) if sources else \
        "None - no document passage was used for this answer."
    unr = "\n".join(f"- {u}" for u in unresolved) if unresolved else "None."
    return f"{body.strip()}\n\nSources:\n{src}\n\nUnresolved items:\n{unr}\n\n{SAFETY_NOTE}"


def _factor_names(factors: Any, limit: int = 3) -> str:
    names = []
    for f in factors or []:
        names.append(f"{f.get('feature')}={f.get('value')}" if isinstance(f, dict) else str(f))
    return ", ".join(names[:limit])


def fallback_body(results: list[dict], sources: list[dict]) -> str:
    """Deterministic explanation used when the LLM is unavailable."""
    lines: list[str] = []
    number_of = {s["title"]: s["number"] for s in sources}
    for item in results:
        tool, res = item["tool"], item["result"]
        if res.get("status") != "ok":
            continue
        if tool == "predict_attrition_risk":
            lines.append(f"The model estimates a {res.get('risk_band')} attrition risk "
                         f"(probability {float(res.get('risk_probability', 0)):.0%}; confidence: {res.get('confidence')}).")
            if res.get("top_risk_factors"):
                lines.append(f"Main risk factors: {_factor_names(res['top_risk_factors'])}.")
            if res.get("top_protective_factors"):
                lines.append(f"Main protective factors: {_factor_names(res['top_protective_factors'])}.")
        elif tool == "what_if_attrition":
            b, s = res.get("baseline", {}), res.get("scenario", {})
            lines.append(f"In the what-if scenario the modelled risk goes from {float(b.get('risk_probability', 0)):.0%} "
                         f"({b.get('risk_band')}) to {float(s.get('risk_probability', 0)):.0%} ({s.get('risk_band')}), "
                         f"a {res.get('direction')} of {abs(res.get('change_pct_points', 0))} percentage points. "
                         "This is a statistical association, not a guarantee.")
        elif tool == "suggest_retention_levers":
            lev = res.get("levers", [])
            if lev:
                lines.append("Support options that lower the modelled risk the most: " +
                             "; ".join(f"{l['lever']} ({l['change_pct_points']} pts)" for l in lev[:3]) + ".")
        elif tool == RAG_TOOL:
            for r in res.get("results", [])[:3]:
                snippet = " ".join(re.sub(r"[#>*]+", " ", r["text"]).split())
                snippet = snippet[:260].rsplit(" ", 1)[0] + "..." if len(snippet) > 260 else snippet
                kind = "Sample policy" if r.get("origin") == "synthetic" else "Guidance"
                lines.append(f"{kind} [{number_of.get(r['source_title'], '?')}]: {snippet}")
        else:
            lines.append(f"Additional information was obtained from the tool '{tool}'.")
    return "\n\n".join(lines) if lines else (
        "I could not gather enough information to answer this fully. See the unresolved items below.")


def _condense_for_llm(results: list[dict], sources: list[dict]) -> list[dict]:
    number_of = {s["title"]: s["number"] for s in sources}
    out = []
    for item in results:
        tool, res = item["tool"], item["result"]
        if tool == RAG_TOOL and res.get("status") == "ok":
            out.append({"tool": tool, "query": res.get("query"), "passages": [
                {"source_number": number_of.get(r["source_title"]), "origin": r.get("origin"),
                 "page": r.get("page"), "text": " ".join(r["text"].split())[:700]}
                for r in res.get("results", [])]})
        else:
            slim = {k: v for k, v in res.items() if k not in {"disclaimer", "thresholds", "model"}}
            text = json.dumps(slim, ensure_ascii=False, default=str)
            out.append({"tool": tool, "result": json.loads(text) if len(text) <= 3500 else text[:3500]})
    return out


def _message_text(msg: Any) -> str:
    """AIMessage.content can be a string or a list of blocks (Gemini) - return plain text."""
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content or "")


# ----------------------------------------------------------------------------- main entry points
def generate_final_response(state: dict, llm: Any = None) -> dict:
    """Build the final answer. `llm` is any LangChain chat model (None -> deterministic fallback)."""
    try:
        s = adapt_state(state or {})
        sources = collect_sources(s["results"])
        unresolved, follow_ups = collect_unresolved(s["results"], s["pending_questions"], s["iteration_limit_reached"])

        body = ""
        if llm is not None and (s["results"] or s["assistant_message"]):
            try:
                payload = {
                    "user_request": s["query"],
                    "assistant_message": s["assistant_message"],
                    "next_action": s["next_action"],
                    "TOOL RESULTS": _condense_for_llm(s["results"], sources),
                    "SOURCES": [
                        {"number": x["number"], "title": x["title"], "origin": x["origin"]}
                        for x in sources
                    ],
                    "UNRESOLVED ITEMS": unresolved,
                }
                msg = llm.invoke([("system", SYSTEM_PROMPT),
                                  ("human", json.dumps(payload, ensure_ascii=False, indent=1))])
                body = _message_text(msg).strip()
            except Exception as exc:  # noqa: BLE001 - never crash the graph because of the LLM
                logger.warning(f"Final-response LLM failed ({type(exc).__name__}: {exc}); using fallback text.")
        
        if not body:
            body = (
                s["assistant_message"].strip()
                if s["assistant_message"]
                else fallback_body(s["results"], sources)
            )

        return {
            "final_answer": format_final_answer(body, sources, unresolved),
            "answer_body": body,
            "sources": sources,
            "unresolved_items": unresolved,
            "follow_up_questions": follow_ups,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("generate_final_response failed")
        msg = f"I could not produce a complete answer because of an internal error ({type(exc).__name__})."
        return {"final_answer": format_final_answer(msg, [], [msg]), "answer_body": msg, "sources": [],
                "unresolved_items": [msg], "follow_up_questions": []}


def make_response_node(llm: Any = None, use_llm: bool = True):
    """Return a LangGraph node function: node(state) -> partial state update."""
    holder = {"llm": llm}

    def final_response_node(state: dict) -> dict:
        if use_llm and holder["llm"] is None:
            try:
                from helpers.settings import get_settings
                from infrastructure.llm.LLMFactory import LLMProviderFactory
                holder["llm"] = LLMProviderFactory(get_settings()).create_llm()
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"Could not create the LLM ({type(exc).__name__}: {exc}); using fallback text.")
                holder["llm"] = None
                return generate_final_response(state, None)
        return generate_final_response(state, holder["llm"] if use_llm else None)

    return final_response_node


if __name__ == "__main__":  # demo:  python -m rag.response_node          (uses the LLM if the key is set)
    demo_state = {
        "user_query": "Employee in R&D, lab technician, overtime every week, low job satisfaction. What support can we offer?",
        "tool_results": [
            {"tool": "predict_attrition_risk", "status": "ok", "risk_probability": 0.62, "risk_band": "High",
             "confidence": "medium", "top_risk_factors": [{"feature": "OverTime", "value": "Yes", "effect_pct_points": 14.0}],
             "top_protective_factors": [], "assumed_defaults": ["StockOptionLevel"]},
            {"tool": RAG_TOOL, "status": "ok", "query": "reduce overtime", "result_count": 1, "results": [
                {"rank": 1, "text": "Regular overtime should be the exception. If an employee works overtime most weeks, "
                                    "the manager reviews workload with the employee within two weeks.",
                 "source_title": "Sample Policy: Flexible Work, Workload and Overtime", "publisher": "PeopleThrive project (synthetic)",
                 "url": "", "page": None, "doc_type": "policy", "origin": "synthetic", "score": 0.71}]},
        ],
    }
    print(make_response_node()(demo_state)["final_answer"])
