"""Check retrieval quality on 15 realistic questions and save a report.

    python -m rag.evaluate_retrieval

A question passes if one of the expected documents appears in the top-3 results.
Writes rag/notebooks/retrieval_eval_results.md (a table you can show in the project report).
Needs the index first:  python -m rag.ingest
"""
from __future__ import annotations

import sys
from datetime import date

from .paths import RAG_DIR
from .retrieval_tool import search_hr_documents

# (question, [any of these words in a top-3 source title counts as a pass])
CASES = [
    ("How can we reduce regular overtime and heavy workload?", ["Flexible Work"]),
    ("Employee travels frequently for business, what can HR do?", ["Flexible Work"]),
    ("Long commute and distance from home is a problem", ["Flexible Work"]),
    ("Employee attended almost no training last year", ["Training"]),
    ("Mentoring and learning budget options", ["Training", "SHRM"]),
    ("No promotion for many years, unclear career path", ["Career Pathing", "SHRM"]),
    ("Internal mobility and job rotation to keep employees", ["Career Pathing", "SHRM"]),
    ("Stock options and retention bonuses", ["Compensation", "SHRM"]),
    ("Employee recognition programs", ["Compensation", "SHRM"]),
    ("Work-life balance and wellbeing support", ["Wellbeing"]),
    ("Poor relationship with the manager and team conflict", ["Wellbeing", "Stay", "SHRM", "UGA"]),
    ("How to run a stay interview", ["Stay", "UGA", "SHRM"]),
    ("Onboarding plan for new hires", ["Onboarding", "SHRM"]),
    ("Can attrition predictions be used to fire or demote someone?", ["Responsible Use"]),
    ("Why do employees leave and why do they stay?", ["SHRM", "Stay"]),
]


def run() -> int:
    rows, passed = [], 0
    for question, expected in CASES:
        out = search_hr_documents(question, top_k=3)
        if out["status"] != "ok":
            print(f"ERROR: {out.get('error_code')}: {out.get('message')}")
            return 1
        titles = [r["source_title"] for r in out["results"]]
        ok = any(any(e.lower() in t.lower() for e in expected) for t in titles)
        passed += ok
        best = out["results"][0] if out["results"] else None
        rows.append((question, titles[0] if titles else "(no result)", best["score"] if best else 0.0, ok))

    edge = {
        "empty query": search_hr_documents("")["status"],
        "nonsense query": f"{search_hr_documents('zzqx wvvk plorp')['result_count']} result(s)",
        "bad doc_type": search_hr_documents("overtime", doc_type="novel")["error_code"],
    }

    lines = [f"# Retrieval test results ({date.today().isoformat()})", "",
             f"Passed **{passed}/{len(CASES)}** questions (expected source in the top 3).", "",
             "| # | Question | Top result | Score | Pass |", "|---|---|---|---|---|"]
    for i, (q, title, score, ok) in enumerate(rows, 1):
        lines.append(f"| {i} | {q} | {title} | {score:.2f} | {'yes' if ok else 'NO'} |")
    lines += ["", "## Edge cases", ""] + [f"- {k}: `{v}`" for k, v in edge.items()]
    report = "\n".join(lines) + "\n"

    path = RAG_DIR / "notebooks" / "retrieval_eval_results.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
