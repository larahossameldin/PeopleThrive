"""Agent-facing ML tools (used by the LangGraph Tool Node and described to the LLM node).

    from ml.prediction_tool import run_tool, get_tool_specs
    run_tool("predict_attrition_risk", {"employee": {...}})

Every tool:
  * takes plain dicts and returns a JSON-serialisable dict,
  * NEVER raises - failures come back as {"status": "error", ...},
  * returns status "needs_more_info" (not a guess) when core facts are missing,
  * attaches the "decision-support only" disclaimer.

Predictions must never be used for real employment decisions.
"""
from __future__ import annotations

import json

from .predictor import ModelNotFoundError, get_predictor

DISCLAIMER = (
    "Decision-support estimate only. This is a statistical model trained on a public, "
    "synthetic IBM dataset. It must NOT be used to make or justify real employment decisions "
    "(hiring, firing, promotion, pay, discipline, redundancy). Use it only to start supportive "
    "conversations and to point to employee support options."
)
WHAT_IF_NOTE = (
    "What-if results show how the MODEL's estimate changes. They reflect statistical associations "
    "in historical data, not proof that the change would cause the employee to stay."
)

FIELD_HELP = {
    "BusinessTravel": "How often does the employee travel for work?",
    "Department": "Which department does the employee work in?",
    "DistanceFromHome": "Distance from home to work (km/miles as in the dataset).",
    "Education": "Education level (1=Below College, 2=College, 3=Bachelor, 4=Master, 5=Doctor).",
    "EducationField": "Field of education.",
    "EnvironmentSatisfaction": "Satisfaction with work environment (1=Low ... 4=Very High).",
    "JobInvolvement": "Job involvement (1=Low ... 4=Very High).",
    "JobLevel": "Job level (1 = entry ... 5 = senior).",
    "JobRole": "What is the employee's job role?",
    "JobSatisfaction": "Job satisfaction (1=Low ... 4=Very High).",
    "MonthlyIncome": "Monthly income (same currency/units as the dataset).",
    "NumCompaniesWorked": "Number of companies the employee has worked for.",
    "OverTime": "Does the employee regularly work overtime (Yes/No)?",
    "PercentSalaryHike": "Last salary increase, in percent.",
    "PerformanceRating": "Performance rating (1=Low, 2=Good, 3=Excellent, 4=Outstanding).",
    "RelationshipSatisfaction": "Satisfaction with working relationships (1=Low ... 4=Very High).",
    "StockOptionLevel": "Stock option level (0-3).",
    "TotalWorkingYears": "Total years of working experience.",
    "TrainingTimesLastYear": "Number of training sessions attended last year.",
    "WorkLifeBalance": "Work-life balance (1=Bad, 2=Good, 3=Better, 4=Best).",
    "YearsAtCompany": "Years at the company.",
    "YearsInCurrentRole": "Years in the current role.",
    "YearsSinceLastPromotion": "Years since last promotion.",
    "YearsWithCurrManager": "Years with the current manager.",
}


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


def _error(code: str, message: str, tool: str, **extra) -> dict:
    return {"status": "error", "tool": tool, "error_code": code, "message": message,
            **extra, "disclaimer": DISCLAIMER}


def _needs_info(tool: str, v: dict, meta: dict) -> dict:
    return {
        "status": "needs_more_info", "tool": tool,
        "message": "Core information is missing, so no estimate was produced.",
        "missing_fields": v["missing_core"],
        "questions_to_ask": [{"field": f, "question": FIELD_HELP[f],
                              "allowed_values": meta["categories"].get(f)} for f in v["missing_core"]],
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------------- tools
def predict_attrition_risk(employee: dict) -> dict:
    """Estimate attrition risk for ONE employee (probability, band, main factors)."""
    tool = "predict_attrition_risk"
    try:
        pr = get_predictor()
        meta = pr.meta
        v = pr.prepare(employee)
        if v["errors"]:
            return _error("invalid_input", "Some fields are invalid.", tool, details=v["errors"])
        if v["missing_core"]:
            return _needs_info(tool, v, meta)
        p = pr.proba([v["values"]])[0]
        up, down = pr.explain(v["values"], p)
        completeness = len(v["clean"]) / len(meta["features"])
        optional_missing = [f for f in meta["importance_order"] if f in v["assumed"]][:5]
        return {
            "status": "ok", "tool": tool,
            "risk_probability": _r(p), "risk_band": pr.band(p),
            "thresholds": meta["thresholds"], "population_base_rate": meta["base_rate"],
            "input_completeness": _r(completeness, 2),
            "confidence": "high" if completeness >= 0.9 else "medium" if completeness >= 0.7 else "low",
            "top_risk_factors": up, "top_protective_factors": down,
            "assumed_defaults": v["assumed"],
            "optional_fields_that_would_help": [{"field": f, "question": FIELD_HELP[f]} for f in optional_missing],
            "ignored_fields": v["ignored"], "warnings": v["warnings"],
            "model": {"name": meta["model_name"], "test_roc_auc": meta["metrics"]["roc_auc"]},
            "disclaimer": DISCLAIMER,
        }
    except ModelNotFoundError as exc:
        return _error("model_not_found", str(exc), tool)
    except Exception as exc:  # noqa: BLE001 - tools must never raise
        return _error("tool_failure", f"{type(exc).__name__}: {exc}", tool)


def what_if_attrition(employee: dict, changes: dict) -> dict:
    """Compare the baseline estimate with a hypothetical scenario (`changes` = fields to override)."""
    tool = "what_if_attrition"
    try:
        pr = get_predictor()
        meta = pr.meta
        v = pr.prepare(employee)
        ch = pr.validate(changes, strict_unknown=True)
        errors = v["errors"] + ch["errors"]
        if errors:
            return _error("invalid_input", "Some fields are invalid.", tool, details=errors)
        if v["missing_core"]:
            return _needs_info(tool, v, meta)
        if not ch["clean"]:
            return _error("empty_changes", "Provide at least one field to change.", tool)

        base_vals = v["values"]
        scen_vals = {**base_vals, **ch["clean"]}
        actual = {f: x for f, x in ch["clean"].items() if base_vals[f] != x}
        if not actual:
            return _error("no_effective_change", "The requested values equal the current ones.", tool)
        singles = [{**base_vals, f: x} for f, x in actual.items()]
        probs = pr.proba([base_vals, scen_vals] + singles)
        p0, p1, p_single = probs[0], probs[1], probs[2:]
        delta = p1 - p0

        warns = v["warnings"] + ch["warnings"] + pr.consistency_warnings(scen_vals)
        fixed = [f for f in actual if f not in meta["actionable_fields"]]
        if fixed:
            warns.append(f"{fixed} are not things HR can directly change; treat as purely illustrative.")
        assumed_changed = [f for f in actual if f in v["assumed"]]
        if assumed_changed:
            warns.append(f"Baseline for {assumed_changed} was assumed (not provided).")
        return {
            "status": "ok", "tool": tool,
            "baseline": {"risk_probability": _r(p0), "risk_band": pr.band(p0)},
            "scenario": {"risk_probability": _r(p1), "risk_band": pr.band(p1)},
            "change_pct_points": _r(delta * 100, 1),
            "direction": "decrease" if delta < -0.005 else "increase" if delta > 0.005 else "no meaningful change",
            "applied_changes": {f: {"from": base_vals[f], "to": x} for f, x in actual.items()},
            "effect_of_each_change_alone": [{"feature": f, "change_pct_points": _r((p - p0) * 100, 1)}
                                            for f, p in zip(actual, p_single)],
            "warnings": warns, "interpretation_note": WHAT_IF_NOTE, "disclaimer": DISCLAIMER,
        }
    except ModelNotFoundError as exc:
        return _error("model_not_found", str(exc), tool)
    except Exception as exc:  # noqa: BLE001
        return _error("tool_failure", f"{type(exc).__name__}: {exc}", tool)


def suggest_retention_levers(employee: dict, top_k: int = 5) -> dict:
    """Try common supportive 'levers' and rank them by modelled risk reduction."""
    tool = "suggest_retention_levers"
    try:
        pr = get_predictor()
        v = pr.prepare(employee)
        if v["errors"]:
            return _error("invalid_input", "Some fields are invalid.", tool, details=v["errors"])
        if v["missing_core"]:
            return _needs_info(tool, v, pr.meta)
        base = v["values"]
        cand = pr.lever_candidates(base)
        probs = pr.proba([base] + [{**base, **c} for _, c in cand])
        p0 = probs[0]
        ranked = sorted(
            ({"lever": name, "changes": c, "risk_after": _r(p),
              "change_pct_points": _r((p - p0) * 100, 1),
              "uses_assumed_value": any(f in v["assumed"] for f in c)}
             for (name, c), p in zip(cand, probs[1:]) if p - p0 < -0.005),
            key=lambda d: d["change_pct_points"])[:int(top_k)]
        return {
            "status": "ok", "tool": tool,
            "baseline": {"risk_probability": _r(p0), "risk_band": pr.band(p0)},
            "levers": ranked,
            "message": ("No tested lever lowers the modelled risk meaningfully." if not ranked
                        else "Ranked by modelled risk reduction (each lever tested alone)."),
            "warnings": v["warnings"], "interpretation_note": WHAT_IF_NOTE, "disclaimer": DISCLAIMER,
        }
    except ModelNotFoundError as exc:
        return _error("model_not_found", str(exc), tool)
    except Exception as exc:  # noqa: BLE001
        return _error("tool_failure", f"{type(exc).__name__}: {exc}", tool)


# ------------------------------------------------------------------------ registry / specs
def get_tool_specs() -> list[dict]:
    """JSON-schema tool descriptions for the LLM decision node (M5)."""
    meta = get_predictor().meta
    props: dict[str, dict] = {}
    for f in meta["features"]:
        if f in meta["categories"]:
            props[f] = {"type": "string", "enum": meta["categories"][f], "description": FIELD_HELP[f]}
        else:
            r = meta["numeric_ranges"][f]
            props[f] = {"type": "number", "minimum": r["min"], "maximum": r["max"], "description": FIELD_HELP[f]}
    emp = {"type": "object", "properties": props,
           "description": ("Employee facts. REQUIRED core fields: " + ", ".join(meta["core_fields"]) +
                           ". Other fields optional (typical values are assumed). "
                           "Do not send names, ids, age, gender or marital status.")}
    return [
        {"name": "predict_attrition_risk",
         "description": ("Estimate one employee's attrition risk (probability + Low/Medium/High band) with top "
                         "risk/protective factors. Returns status 'needs_more_info' with questions if core "
                         "fields are missing. Decision support only - never for real employment decisions."),
         "input_schema": {"type": "object", "properties": {"employee": emp}, "required": ["employee"]}},
        {"name": "what_if_attrition",
         "description": ("Re-estimate risk after hypothetical changes (e.g. OverTime -> 'No', JobSatisfaction -> 4). "
                         "Use when the user asks 'what if' or to test a support option. Shows baseline vs scenario "
                         "and the effect of each change."),
         "input_schema": {"type": "object",
                          "properties": {"employee": emp,
                                         "changes": {"type": "object", "properties": props,
                                                     "description": "Fields to override."}},
                          "required": ["employee", "changes"]}},
        {"name": "suggest_retention_levers",
         "description": ("Automatically test common supportive levers (less overtime, training, stock options, "
                         "career discussion...) and rank them by modelled risk reduction. Use after a "
                         "Medium/High prediction to find support options."),
         "input_schema": {"type": "object",
                          "properties": {"employee": emp,
                                         "top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
                          "required": ["employee"]}},
    ]


TOOLS = {"predict_attrition_risk": predict_attrition_risk,
         "what_if_attrition": what_if_attrition,
         "suggest_retention_levers": suggest_retention_levers}


def run_tool(name: str, args: dict) -> dict:
    """Single entry point for the LangGraph Tool Node (M6): run_tool(name, args) -> dict."""
    fn = TOOLS.get(name)
    if fn is None:
        return _error("unknown_tool", f"Unknown tool '{name}'. Available: {list(TOOLS)}", str(name))
    if not isinstance(args, dict):
        return _error("invalid_input", "Tool arguments must be a dictionary.", name)
    try:
        return fn(**args)
    except TypeError as exc:
        return _error("invalid_input", f"Bad arguments for {name}: {exc}", name)


if __name__ == "__main__":  # quick smoke test:  python -m ml.prediction_tool
    demo = {"JobRole": "Laboratory Technician", "Department": "Research & Development", "JobLevel": 1,
            "MonthlyIncome": 2400, "OverTime": "Yes", "JobSatisfaction": 2, "StockOptionLevel": 0,
            "YearsAtCompany": 2, "BusinessTravel": "Travel_Frequently"}
    print(json.dumps(predict_attrition_risk(demo), indent=2))
    print(json.dumps(what_if_attrition(demo, {"OverTime": "No"}), indent=2))
