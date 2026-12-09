"""Population Stability Index (PSI) drift check between training data and live traffic.

Rule of thumb: PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 investigate / retrain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.25) -> pd.DataFrame:
    rows = [{"feature": c, "psi": round(psi(reference[c].to_numpy(), current[c].to_numpy()), 4)}
            for c in reference.columns if c != "Time"]
    report = pd.DataFrame(rows).sort_values("psi", ascending=False)
    report["status"] = np.select([report.psi > threshold, report.psi > 0.1],
                                 ["drift", "watch"], default="stable")
    return report.reset_index(drop=True)
