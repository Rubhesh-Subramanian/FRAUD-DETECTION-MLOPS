"""Train candidate models, pick the best by PR-AUC, choose a cost-optimal alert threshold.

    python -m fraud.train --data openml      # real public dataset
    python -m fraud.train --data synthetic   # quick run, used in CI
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, TARGET, load_openml, make_synthetic, time_split

# Business assumptions, stated explicitly so they can be challenged
REVIEW_COST_GBP = 5.0          # analyst time to check one alert
RECOVERY_RATE_IF_CAUGHT = 1.0  # a caught fraud is fully prevented


@dataclass
class Result:
    name: str
    pr_auc: float
    roc_auc: float


def candidates(seed: int = 0) -> dict[str, object]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1,
            random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, class_weight="balanced", random_state=seed),
    }


def expected_cost(y: np.ndarray, p: np.ndarray, amount: np.ndarray, threshold: float) -> float:
    """Missed frauds cost their amount; every alert costs a review."""
    alert = p >= threshold
    missed = (y == 1) & ~alert
    return float(amount[missed].sum() + alert.sum() * REVIEW_COST_GBP
                 - amount[(y == 1) & alert].sum() * (1 - RECOVERY_RATE_IF_CAUGHT))


def best_threshold(y: np.ndarray, p: np.ndarray, amount: np.ndarray) -> tuple[float, float]:
    grid = np.unique(np.quantile(p, np.linspace(0.80, 0.9995, 400)))
    costs = [(expected_cost(y, p, amount, t), t) for t in grid]
    cost, t = min(costs)
    return float(t), cost


def recall_at_precision(y: np.ndarray, p: np.ndarray, min_precision: float = 0.8) -> float:
    precision, recall, _ = precision_recall_curve(y, p)
    ok = recall[precision >= min_precision]
    return float(ok.max()) if ok.size else 0.0


def train(df: pd.DataFrame, out_dir: Path, seed: int = 0) -> dict:
    train_df, test_df = time_split(df)
    # Last 20% of the training period is a validation set for model and threshold choice
    fit_df, val_df = time_split(train_df, test_fraction=0.2)

    results, models = [], {}
    for name, model in candidates(seed).items():
        model.fit(fit_df[FEATURES], fit_df[TARGET])
        p = model.predict_proba(val_df[FEATURES])[:, 1]
        results.append(Result(name, average_precision_score(val_df[TARGET], p),
                              roc_auc_score(val_df[TARGET], p)))
        models[name] = model
    best = max(results, key=lambda r: r.pr_auc)
    model = models[best.name]

    p_val = model.predict_proba(val_df[FEATURES])[:, 1]
    threshold, _ = best_threshold(val_df[TARGET].to_numpy(), p_val, val_df["Amount"].to_numpy())

    # Final, untouched test period
    y, amt = test_df[TARGET].to_numpy(), test_df["Amount"].to_numpy()
    p_test = model.predict_proba(test_df[FEATURES])[:, 1]
    alert = p_test >= threshold
    no_model_cost = float(amt[y == 1].sum())
    model_cost = expected_cost(y, p_test, amt, threshold)
    metrics = {
        "model": best.name,
        "validation": {r.name: {"pr_auc": round(r.pr_auc, 4), "roc_auc": round(r.roc_auc, 4)}
                       for r in results},
        "test": {
            "pr_auc": round(average_precision_score(y, p_test), 4),
            "roc_auc": round(roc_auc_score(y, p_test), 4),
            "recall_at_80_precision": round(recall_at_precision(y, p_test, 0.8), 4),
            "threshold": round(threshold, 6),
            "alerts": int(alert.sum()),
            "frauds_caught": int((alert & (y == 1)).sum()),
            "frauds_total": int(y.sum()),
            "cost_no_model_gbp": round(no_model_cost, 2),
            "cost_with_model_gbp": round(model_cost, 2),
            "saving_gbp": round(no_model_cost - model_cost, 2),
        },
        "assumptions": {"review_cost_gbp": REVIEW_COST_GBP},
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": {"fit": len(fit_df), "validation": len(val_df), "test": len(test_df)},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURES, "version": version,
                 "reference": train_df[FEATURES].sample(min(5000, len(train_df)), random_state=seed)},
                out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _log_mlflow(metrics, model)
    return metrics


def _log_mlflow(metrics: dict, model: object) -> None:
    """Log to MLflow when it is installed (pip install '.[mlflow]'); otherwise skip."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        return
    with mlflow.start_run(run_name=metrics["model"]):
        mlflow.log_param("model", metrics["model"])
        mlflow.log_metrics({k: v for k, v in metrics["test"].items() if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(model, "model")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["openml", "synthetic"], default="synthetic")
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    args = p.parse_args()
    df = load_openml() if args.data == "openml" else make_synthetic()
    print(json.dumps(train(df, args.out), indent=2))


if __name__ == "__main__":
    main()
