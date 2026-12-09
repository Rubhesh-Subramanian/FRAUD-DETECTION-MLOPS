"""Data loading.

Real data: the public "credit card fraud" dataset (284,807 European card transactions,
492 frauds, features V1-V28 are PCA components) from OpenML, id 1597.
Synthetic data with the same schema is used in tests and CI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
TARGET = "Class"


def load_openml() -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=1597, as_frame=True, parser="auto").frame
    df[TARGET] = df[TARGET].astype(int)
    return df[[*FEATURES, TARGET]]


def make_synthetic(n: int = 20_000, fraud_rate: float = 0.01, seed: int = 0) -> pd.DataFrame:
    """Imbalanced data where fraud is shifted on a few components and has a different amount profile."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 28))
    shift = np.zeros(28)
    shift[[0, 2, 3, 9, 13]] = [-2.0, -1.5, 1.8, -1.2, -2.2]
    X[y == 1] += shift + rng.normal(scale=0.8, size=(y.sum(), 28))
    amount = np.where(y == 1, rng.gamma(2.0, 60.0, n), rng.gamma(1.5, 40.0, n)).round(2)
    time = np.sort(rng.uniform(0, 172_800, n))  # two days, in seconds, like the real data
    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df[TARGET] = y
    return df


def time_split(df: pd.DataFrame, test_fraction: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on earlier transactions, test on later ones, as in production. A random split
    would leak future patterns into training and overstate performance."""
    df = df.sort_values("Time")
    cut = int(len(df) * (1 - test_fraction))
    return df.iloc[:cut], df.iloc[cut:]
