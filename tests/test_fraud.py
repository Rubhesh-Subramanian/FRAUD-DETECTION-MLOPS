import importlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud.data import FEATURES, make_synthetic, time_split
from fraud.monitor import drift_report, psi
from fraud.train import best_threshold, expected_cost, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metrics = train(make_synthetic(n=8000, fraud_rate=0.02, seed=1), out)
    return out, metrics


def test_time_split_has_no_leakage():
    train_df, test_df = time_split(make_synthetic(n=1000))
    assert train_df["Time"].max() <= test_df["Time"].min()


def test_expected_cost_counts_missed_fraud_and_reviews():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.1])
    amount = np.array([100.0, 20.0, 50.0, 10.0])
    # Alerts on the first two (2 reviews x £5), misses the £50 fraud
    assert expected_cost(y, p, amount, threshold=0.5) == 60.0


def test_threshold_beats_alerting_on_nothing():
    y = np.array([0] * 95 + [1] * 5)
    p = np.concatenate([np.linspace(0, 0.4, 95), np.full(5, 0.9)])
    amount = np.full(100, 100.0)
    _, cost = best_threshold(y, p, amount)
    assert cost < expected_cost(y, p, amount, threshold=1.1)


def test_training_learns_signal_and_saves_artifacts(trained):
    out, metrics = trained
    assert (out / "model.joblib").exists() and (out / "metrics.json").exists()
    assert metrics["test"]["pr_auc"] > 0.5  # base rate is ~0.02
    assert metrics["test"]["saving_gbp"] > 0


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000)) < 0.1
    assert psi(ref, rng.normal(loc=1.0, size=5000)) > 0.25


def test_drift_report_flags_shifted_feature():
    ref = make_synthetic(n=3000, seed=0)[FEATURES]
    cur = make_synthetic(n=3000, seed=1)[FEATURES]
    cur["Amount"] = cur["Amount"] * 3
    report = drift_report(ref, cur)
    assert report.iloc[0]["feature"] == "Amount" and report.iloc[0]["status"] == "drift"


def test_api_scores_transactions(trained, monkeypatch):
    out, _ = trained
    monkeypatch.setenv("MODEL_PATH", str(out / "model.joblib"))
    from fraud import serve
    serve = importlib.reload(serve)
    client = TestClient(serve.app)

    assert client.get("/health").json()["status"] == "ok"
    tx = make_synthetic(n=5, seed=3)[FEATURES].iloc[0].to_dict()
    r = client.post("/score", json=tx)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1 and isinstance(body["alert"], bool)

    batch = client.post("/score/batch", json=[tx, tx])
    assert batch.status_code == 200 and len(batch.json()) == 2


def test_api_rejects_invalid_input(trained, monkeypatch):
    out, _ = trained
    monkeypatch.setenv("MODEL_PATH", str(out / "model.joblib"))
    from fraud import serve
    client = TestClient(importlib.reload(serve).app)
    tx = make_synthetic(n=1)[FEATURES].iloc[0].to_dict()
    tx["Amount"] = -5
    assert client.post("/score", json=tx).status_code == 422
    del tx["V1"]
    assert client.post("/score", json=tx).status_code == 422
