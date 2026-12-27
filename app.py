"""
Credit Card Fraud Scoring API

Loads the best model from baseline.py and serves predictions.

Run:
    uvicorn app:app --reload --port 8000

Endpoints:
    GET  /health          — service + model info
    POST /predict         — score a single transaction
    GET  /model-info      — feature schema + threshold
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

ARTIFACTS_PATH = Path("outputs/best_model.joblib")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class Transaction(BaseModel):
    Time: float = Field(..., description="Seconds since first transaction")
    Amount: float = Field(..., ge=0, description="Transaction amount")
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    @field_validator("Time")
    @classmethod
    def time_non_negative(cls, v):
        if v < 0:
            raise ValueError("Time must be non-negative")
        return v


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model: str
    model_auprc: float
    amount: float
    expected_loss_if_approved: float


# ---------------------------------------------------------------------------
# App lifecycle — load artifacts once
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ARTIFACTS_PATH.exists():
        raise RuntimeError(
            f"{ARTIFACTS_PATH} not found. Run baseline.py first."
        )
    art = joblib.load(ARTIFACTS_PATH)
    app.state.model = art["model"]
    app.state.scaler = art["scaler"]
    app.state.threshold = float(art["threshold"])
    app.state.feature_cols = art["feature_cols"]
    app.state.best_key = art["best_key"]
    app.state.auprc = float(art["auprc"])
    yield
    # no cleanup needed


app = FastAPI(
    title="Credit Card Fraud Scoring API",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_vector(tx: Transaction, feature_cols: list[str], scaler) -> np.ndarray:
    """Build scaled feature vector in the exact order baseline.py used."""
    raw = tx.model_dump()
    df = {col: raw[col] for col in feature_cols}
    # Scale Time and Amount with the train-fitted scaler
    scaled = scaler.transform([[df["Time"], df["Amount"]]])[0]
    df["Time"], df["Amount"] = float(scaled[0]), float(scaled[1])
    return np.array([[df[c] for c in feature_cols]], dtype=float)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": app.state.best_key,
        "auprc": app.state.auprc,
    }


@app.get("/model-info")
def model_info():
    return {
        "model": app.state.best_key,
        "auprc": app.state.auprc,
        "threshold": app.state.threshold,
        "feature_names": app.state.feature_cols,
        "note": (
            "V1–V28 are PCA components (anonymised). "
            "Time and Amount are raw transaction values."
        ),
    }


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction) -> Prediction:
    try:
        vec = _to_vector(tx, app.state.feature_cols, app.state.scaler)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Feature error: {e}")

    proba = float(app.state.model.predict_proba(vec)[0, 1])
    is_fraud = proba >= app.state.threshold

    # Business framing: expected loss if we approve
    # = P(fraud) * amount. Caller can compare to investigation cost.
    expected_loss = proba * tx.Amount

    return Prediction(
        fraud_probability=proba,
        is_fraud=is_fraud,
        threshold=app.state.threshold,
        model=app.state.best_key,
        model_auprc=app.state.auprc,
        amount=tx.Amount,
        expected_loss_if_approved=expected_loss,
    )