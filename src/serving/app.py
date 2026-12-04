"""FastAPI scoring service: artifacts load once, input is validated, failures degrade."""
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.data_pipeline import apply_scaler
from src.serving.schemas import HealthResponse, PredictionResponse, Transaction

log = logging.getLogger("fraud-api")
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
# Used only if even model_meta.json is unreadable; roughly the training fraud rate.
DEFAULT_PRIOR = 0.0018

state = {"model": None, "scaler": None, "meta": {}}
stats = {"requests": 0, "fallbacks": 0, "latency_ms": deque(maxlen=10_000)}


def load_artifacts() -> None:
    # Loaded once at startup, never per request, so scoring latency excludes disk I/O.
    state["meta"] = json.loads((ARTIFACT_DIR / "model_meta.json").read_text())
    state["scaler"] = joblib.load(ARTIFACT_DIR / "scaler.joblib")
    state["model"] = joblib.load(ARTIFACT_DIR / "model.joblib")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        load_artifacts()
    except Exception:
        # Stay up in degraded mode: /health reports it and /predict falls back.
        log.exception("Artifact load failed; serving fallback only")
    yield


app = FastAPI(title="Fraud scoring service", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # The default handler echoes the offending input back; for a NaN/inf value
    # that cannot be JSON-serialised and turns a client error into a 500.
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


def score(tx: Transaction) -> float:
    # Column order must match training exactly; the same apply_scaler used in
    # training is reused here so serving cannot drift from the fitted pipeline.
    row = pd.DataFrame([tx.model_dump()])[state["meta"]["feature_order"]]
    row = apply_scaler(row, state["scaler"])
    return float(state["model"].predict_proba(row)[0, 1])


@app.get("/health", response_model=HealthResponse)
def health():
    loaded = state["model"] is not None
    body = {"status": "ok" if loaded else "degraded", "model_loaded": loaded}
    # 503 when degraded so a load balancer stops routing here.
    return JSONResponse(body, status_code=200 if loaded else 503)


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: Transaction):
    t0 = time.perf_counter()
    meta = state["meta"]
    fallback = False
    try:
        if state["model"] is None:
            raise RuntimeError("model not loaded")
        prob = score(tx)
    except Exception:
        log.exception("Scoring failed; returning prior")
        prob = float(meta.get("train_fraud_rate", DEFAULT_PRIOR))
        fallback = True
        stats["fallbacks"] += 1

    threshold = float(meta.get("threshold", 1.0))
    stats["requests"] += 1
    stats["latency_ms"].append((time.perf_counter() - t0) * 1000)
    return PredictionResponse(
        transaction_id=tx.transaction_id,
        fraud_probability=prob,
        # A fallback prior is not evidence of fraud, so it never raises a flag.
        is_fraud=(not fallback) and prob >= threshold,
        threshold=threshold,
        fallback_used=fallback,
    )


@app.get("/metrics")
def metrics():
    lat = np.array(stats["latency_ms"]) if stats["latency_ms"] else np.array([0.0])
    return {
        "requests": stats["requests"],
        "fallbacks": stats["fallbacks"],
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
    }
