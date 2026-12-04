"""API contract and inference-integrity tests. Run `python -m src.train` first."""
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.serving import app as app_module

ARTIFACTS = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
pytestmark = pytest.mark.skipif(
    not (ARTIFACTS / "model.joblib").exists(), reason="train the model first")


def payload(**overrides):
    body = {f"V{i}": 0.0 for i in range(1, 29)}
    body["Amount"] = 25.0
    body.update(overrides)
    return body


@pytest.fixture()
def client():
    # Context manager form is required so the startup hook loads artifacts.
    with TestClient(app_module.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_valid_prediction(client):
    r = client.post("/predict", json=payload(transaction_id="t1"))
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["transaction_id"] == "t1" and body["fallback_used"] is False


def test_missing_field_rejected(client):
    body = payload()
    del body["V7"]
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_field_rejected(client):
    assert client.post("/predict", json=payload(extra_col=1)).status_code == 422


@pytest.mark.parametrize("amount", [-5, 10_000_000, "abc"])
def test_bad_amount_rejected(client, amount):
    assert client.post("/predict", json=payload(Amount=amount)).status_code == 422


def test_extreme_but_allowed_value_scores(client):
    r = client.post("/predict", json=payload(V1=500.0, Amount=900_000))
    assert r.status_code == 200


def test_fallback_when_scoring_fails(client, monkeypatch):
    def boom(_):
        raise RuntimeError("model exploded")
    monkeypatch.setattr(app_module, "score", boom)
    body = client.post("/predict", json=payload()).json()
    assert body["fallback_used"] is True and body["is_fraud"] is False


def test_nan_literal_rejected_not_500(client):
    body = json.dumps(payload()).replace('"V1": 0.0', '"V1": NaN')
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
