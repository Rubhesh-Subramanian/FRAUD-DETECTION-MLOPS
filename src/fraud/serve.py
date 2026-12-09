"""Scoring API.  uvicorn fraud.serve:app --port 8000"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from .data import FEATURES

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))

# Request schema generated from the feature list so it can never drift from the model
_fields = {f: (float, Field(...)) for f in FEATURES}
_fields["Amount"] = (float, Field(..., ge=0))
Transaction = create_model("Transaction", **_fields)


class Score(BaseModel):
    fraud_probability: float
    alert: bool
    threshold: float
    model_version: str


@lru_cache(maxsize=1)
def bundle() -> dict:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"No model at {MODEL_PATH}. Run `python -m fraud.train` first.")
    return joblib.load(MODEL_PATH)  # artifact produced by our own training job


app = FastAPI(title="Fraud scoring API", version="1.0.0")


@app.get("/health")
def health() -> dict:
    try:
        b = bundle()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return {"status": "ok", "model_version": b["version"]}


@app.post("/score", response_model=Score)
def score(tx: Transaction) -> Score:  # type: ignore[valid-type]
    b = bundle()
    row = pd.DataFrame([tx.model_dump()])[b["features"]]
    p = float(b["model"].predict_proba(row)[0, 1])
    return Score(fraud_probability=round(p, 6), alert=p >= b["threshold"],
                 threshold=round(b["threshold"], 6), model_version=b["version"])


@app.post("/score/batch", response_model=list[Score])
def score_batch(txs: list[Transaction]) -> list[Score]:  # type: ignore[valid-type]
    if len(txs) > 1000:
        raise HTTPException(status_code=413, detail="Maximum 1000 transactions per batch")
    b = bundle()
    rows = pd.DataFrame([t.model_dump() for t in txs])[b["features"]]
    probs = b["model"].predict_proba(rows)[:, 1]
    return [Score(fraud_probability=round(float(p), 6), alert=bool(p >= b["threshold"]),
                  threshold=round(b["threshold"], 6), model_version=b["version"]) for p in probs]
