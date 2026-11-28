"""Prediction engine: loads the saved model and does the maths.

This module knows about the model and the data schema (validation, probabilities,
risk bands, explanations). It does NOT format agent responses - that is the job of
`prediction_tool.py`.

    from ml.predictor import get_predictor
    p = get_predictor()
    prep = p.prepare({"OverTime": "Yes", ...})
    prob = p.proba([prep["values"]])[0]
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn

from .preprocessing import MODEL_PATH


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model file does not exist yet."""


def _nk(key: Any) -> str:
    """Normalise a field name: 'job_satisfaction' / 'Job Satisfaction' -> 'jobsatisfaction'."""
    return re.sub(r"[\s_\-]+", "", str(key)).lower()


def _clean_text(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower().replace("&", "and"))


class AttritionPredictor:
    def __init__(self, model_path: str | Path | None = None):
        path = Path(model_path) if model_path else MODEL_PATH
        if not path.is_file():
            raise ModelNotFoundError(
                f"Trained model not found at {path}. Train it first:  python -m ml.train")
        bundle = joblib.load(path)
        self.pipeline = bundle["pipeline"]
        self.meta: dict = bundle["metadata"]
        self._keymap = {_nk(f): f for f in self.meta["features"]}
        self._excluded = {_nk(f): f for f in self.meta["excluded_columns"]}
        trained = self.meta.get("sklearn_version", "")
        if trained and trained.split(".")[:2] != sklearn.__version__.split(".")[:2]:
            warnings.warn(f"Model trained with scikit-learn {trained}, running {sklearn.__version__}. "
                          f"If loading or predictions misbehave, re-run: python -m ml.train")

    #validation
    def _coerce(self, field: str, value: Any) -> tuple[Any, str | None, str | None]:
        """Return (clean_value, error, warning) for one field."""
        m = self.meta
        if field in m["categories"]:
            allowed = m["categories"][field]
            if isinstance(value, bool):
                value = "Yes" if value else "No"
            lookup = {_clean_text(a): a for a in allowed}
            key = _clean_text(value)
            if key in lookup:
                return lookup[key], None, None
            return None, f"'{field}': '{value}' is not valid. Allowed values: {allowed}", None

        spec = m["numeric_ranges"][field]
        if isinstance(value, bool) or value is None:
            return None, f"'{field}': expected a number, got {value!r}", None
        try:
            num = float(value)
        except (TypeError, ValueError):
            return None, f"'{field}': expected a number, got {value!r}", None
        if num != num or num in (float("inf"), float("-inf")):
            return None, f"'{field}': value must be a finite number", None
        if spec["ordinal"]:
            if not num.is_integer() or not (spec["min"] <= num <= spec["max"]):
                return None, (f"'{field}': must be a whole number between "
                              f"{int(spec['min'])} and {int(spec['max'])}"), None
            return int(num), None, None
        if num < 0:
            return None, f"'{field}': cannot be negative", None
        warn = None
        if num < spec["min"] or num > spec["max"]:
            warn = (f"'{field}'={num:g} is outside the range seen in training data "
                    f"({spec['min']:g}-{spec['max']:g}); the estimate is less reliable.")
        return (int(num) if num.is_integer() and spec["integer"] else num), None, warn

    def validate(self, data: Any, *, strict_unknown: bool = False) -> dict:
        """Validate a (possibly partial) employee dict.

        Returns {"clean", "errors", "warnings", "ignored"}. Sensitive / ID / unknown fields are
        silently listed under "ignored" - or reported as errors when strict_unknown=True (what-if changes).
        """
        out: dict = {"clean": {}, "errors": [], "warnings": [], "ignored": []}
        if not isinstance(data, dict) or not data:
            out["errors"].append("Expected a non-empty dictionary of employee fields.")
            return out
        for raw_key, value in data.items():
            k = _nk(raw_key)
            if k in self._keymap:
                field = self._keymap[k]
                val, err, warn = self._coerce(field, value)
                if err:
                    out["errors"].append(err)
                else:
                    out["clean"][field] = val
                    if warn:
                        out["warnings"].append(warn)
            elif strict_unknown:
                if k in self._excluded:
                    out["errors"].append(f"'{raw_key}' is intentionally NOT used by the model "
                                         f"(identifier / sensitive / constant column).")
                else:
                    out["errors"].append(f"Unknown field '{raw_key}'. Valid fields: {self.meta['features']}")
            else:
                out["ignored"].append(str(raw_key))
        return out

    def consistency_warnings(self, v: dict) -> list[str]:
        w = []
        yac = v.get("YearsAtCompany")
        if yac is not None:
            for f in ("YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"):
                if f in v and v[f] > yac:
                    w.append(f"{f} ({v[f]}) is greater than YearsAtCompany ({yac}) - please double-check.")
            if "TotalWorkingYears" in v and yac > v["TotalWorkingYears"]:
                w.append(f"YearsAtCompany ({yac}) is greater than TotalWorkingYears "
                         f"({v['TotalWorkingYears']}) - please double-check.")
        role, dept = v.get("JobRole"), v.get("Department")
        if role and dept and dept not in self.meta["role_to_departments"].get(role, []):
            w.append(f"'{role}' is not normally found in '{dept}' in the training data "
                     f"(usual: {self.meta['role_to_departments'].get(role)}).")
        return w

    def prepare(self, employee: Any) -> dict:
        """Validate, then work out what is missing and what must be assumed.

        Adds: missing_core (fields the agent must ask for), assumed (typical values used for
        everything else not provided) and values (the full 24-feature record to predict on).
        """
        v = self.validate(employee)
        v["missing_core"] = [f for f in self.meta["core_fields"] if f not in v["clean"]]
        v["assumed"] = {f: self.meta["defaults"][f] for f in self.meta["features"] if f not in v["clean"]}
        v["values"] = {**self.meta["defaults"], **v["clean"]}
        v["warnings"] += self.consistency_warnings(v["clean"])
        return v

    #prediction
    def proba(self, rows: list[dict]) -> list[float]:
        """Attrition probability for each full feature dict."""
        df = pd.DataFrame(rows, columns=self.meta["features"])
        return [float(p) for p in self.pipeline.predict_proba(df)[:, 1]]

    def band(self, p: float) -> str:
        t = self.meta["thresholds"]
        return "High" if p >= t["high"] else "Medium" if p >= t["medium"] else "Low"

    def explain(self, values: dict, base_p: float, top: int = 4) -> tuple[list, list]:
        """Occlusion explanation: swap each feature for the typical value and see how risk moves.

        Returns (risk_factors, protective_factors) with effects in percentage points.
        """
        d = self.meta["defaults"]
        feats = [f for f in self.meta["features"] if values[f] != d[f]]
        if not feats:
            return [], []
        probs = self.proba([{**values, f: d[f]} for f in feats])
        effects = sorted(((f, base_p - p) for f, p in zip(feats, probs)), key=lambda t: -t[1])
        up = [{"feature": f, "value": values[f], "effect_pct_points": round(e * 100, 1)}
              for f, e in effects if e > 0.002][:top]
        down = [{"feature": f, "value": values[f], "effect_pct_points": round(e * 100, 1)}
                for f, e in reversed(effects) if e < -0.002][:top]
        return up, down

    def lever_candidates(self, base: dict) -> list[tuple[str, dict]]:
        """Common, supportive changes worth testing for this employee."""
        nr = self.meta["numeric_ranges"]
        cand: list[tuple[str, dict]] = []
        if base["OverTime"] == "Yes":
            cand.append(("Reduce regular overtime", {"OverTime": "No"}))
        travel = {"Travel_Frequently": "Travel_Rarely", "Travel_Rarely": "Non-Travel"}
        if base["BusinessTravel"] in travel:
            cand.append(("Reduce business travel", {"BusinessTravel": travel[base["BusinessTravel"]]}))
        for f, label in [("StockOptionLevel", "Review stock-option / long-term incentive eligibility"),
                         ("TrainingTimesLastYear", "Offer more training / development sessions"),
                         ("JobSatisfaction", "Role-fit and engagement conversation (+1 job satisfaction)"),
                         ("WorkLifeBalance", "Flexibility / well-being support (+1 work-life balance)"),
                         ("EnvironmentSatisfaction", "Improve work environment (+1 satisfaction)"),
                         ("JobInvolvement", "Increase involvement / ownership (+1 job involvement)")]:
            if base[f] < nr[f]["max"]:
                cand.append((label, {f: int(base[f]) + 1}))
        if base["YearsSinceLastPromotion"] >= 2:
            cand.append(("Career-path / promotion-readiness discussion", {"YearsSinceLastPromotion": 0}))
        cand.append(("Compensation review (+10% monthly income)",
                     {"MonthlyIncome": round(base["MonthlyIncome"] * 1.10)}))
        return cand


_PREDICTOR: AttritionPredictor | None = None


def get_predictor(reload: bool = False) -> AttritionPredictor:
    """Load the model once and reuse it (the agent calls tools many times)."""
    global _PREDICTOR
    if _PREDICTOR is None or reload:
        _PREDICTOR = AttritionPredictor()
    return _PREDICTOR
