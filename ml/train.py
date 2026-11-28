"""Train the attrition model and save it to ml/models/attrition_pipeline.pkl

Run from the folder that CONTAINS `ml/`:

    python -m ml.train
    python -m ml.train --data path/to/file.csv --out path/to/model.pkl

The .pkl is a dict:  {"pipeline": <fitted sklearn Pipeline>, "metadata": <dict>}
The pipeline contains the preprocessing, so it accepts raw employee rows.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from . import preprocessing as prep


def _candidates() -> dict:
    """Three models, each with a small tuning grid. No class weights: we want honest probabilities."""
    return {
        "LogisticRegression": (LogisticRegression(max_iter=3000), {"clf__C": [0.05, 0.1, 0.5, 1.0]}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=prep.SEED, n_jobs=-1),
                         {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [3, 8]}),
        "GradientBoosting": (GradientBoostingClassifier(random_state=prep.SEED),
                             {"clf__n_estimators": [100, 200], "clf__max_depth": [2, 3],
                              "clf__learning_rate": [0.05, 0.1]}),
    }


def train(data_path: str | Path | None = None, model_path: str | Path | None = None,
          verbose: bool = True) -> dict:
    """Full training run. Returns the metadata dict (also stored inside the .pkl)."""
    log = print if verbose else (lambda *a, **k: None)
    warnings.filterwarnings("ignore")
    model_path = Path(model_path) if model_path else prep.MODEL_PATH

    # 1. data -> anonymise -> split
    df = prep.load_data(data_path)
    X, y = prep.split_xy(df)
    X_train, X_test, y_train, y_test = prep.split_train_test(X, y)
    numeric, categorical = prep.column_types(X)
    log(f"Data: {df.shape[0]} employees | {X.shape[1]} features "
        f"({len(numeric)} numeric, {len(categorical)} categorical) | attrition rate {y.mean():.1%}")
    log(f"Train {X_train.shape} | Test {X_test.shape}")

    # 2. tune 3 models with 5-fold CV on the training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=prep.SEED)
    pre = prep.build_preprocessor(numeric, categorical)
    searches, rows = {}, []
    for name, (est, grid) in _candidates().items():
        gs = GridSearchCV(Pipeline([("pre", pre), ("clf", est)]), grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        searches[name] = gs
        rows.append((name, gs.best_score_))
        log(f"  {name:<20} CV ROC-AUC = {gs.best_score_:.4f}   {gs.best_params_}")
    best_name = max(rows, key=lambda r: r[1])[0]
    model = searches[best_name].best_estimator_
    log(f"Selected: {best_name}")

    # 3. held-out test metrics
    p_test = model.predict_proba(X_test)[:, 1]
    metrics = {"roc_auc": round(roc_auc_score(y_test, p_test), 4),
               "pr_auc": round(average_precision_score(y_test, p_test), 4),
               "brier": round(brier_score_loss(y_test, p_test), 4),
               "cv_roc_auc": round(float(searches[best_name].best_score_), 4)}

    # 4. risk-band thresholds from out-of-fold predictions on the training set
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    pr, rc, thr = precision_recall_curve(y_train, oof)
    f1s = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)
    t_high = float(thr[f1s.argmax()])
    base_rate = float(y_train.mean())
    t_med = base_rate if base_rate < t_high else t_high / 2
    thresholds = {"medium": round(t_med, 4), "high": round(t_high, 4)}
    flagged = (p_test >= t_high).astype(int)
    metrics.update({"precision_high": round(precision_score(y_test, flagged), 3),
                    "recall_high": round(recall_score(y_test, flagged), 3),
                    "f1_high": round(f1_score(y_test, flagged), 3)})
    band = np.where(p_test >= t_high, "High", np.where(p_test >= t_med, "Medium", "Low"))
    band_rates = {b: round(float(y_test[band == b].mean()), 3) for b in ["Low", "Medium", "High"] if (band == b).any()}

    # 5. which features matter (stored so the tools can suggest what to ask next)
    imp = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                 random_state=prep.SEED, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)

    # 6. save
    metadata = {
        **prep.build_schema(df, X_train),
        "model_name": best_name,
        "best_params": {k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                        for k, v in searches[best_name].best_params_.items()},
        "model_comparison": {n: round(s, 4) for n, s in rows},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "python_version": sys.version.split()[0], "seed": prep.SEED,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "importance_order": importance.index.tolist(),
        "thresholds": thresholds, "base_rate": round(base_rate, 4),
        "test_attrition_rate_by_band": band_rates, "metrics": metrics,
        "intended_use": "Decision support for supportive HR conversations only. "
                        "Not for real employment decisions.",
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "metadata": metadata}, model_path)

    log(f"\nTest ROC-AUC {metrics['roc_auc']} | PR-AUC {metrics['pr_auc']} | Brier {metrics['brier']}")
    log(f"Risk thresholds {thresholds} | observed test attrition by band {band_rates}")
    log(f"Top drivers: {', '.join(importance.index[:5])}")
    log(f"Saved -> {model_path}")
    return metadata


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train the employee-attrition model.")
    ap.add_argument("--data", help="path to the IBM HR CSV (default: ml/data/employee_attrition.csv)")
    ap.add_argument("--out", help="where to save the model (default: ml/models/attrition_pipeline.pkl)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    train(args.data, args.out, verbose=not args.quiet)


if __name__ == "__main__":
    main()
