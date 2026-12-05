"""Schema, edge-case and inference tests. They use a tiny synthetic model, so no dataset is needed."""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from serving.app import app
from src.data_pipeline import FEATURES, clean, split
from src.train import make_pipeline

VALID = {name: 0.0 for name in FEATURES} | {"Amount": 25.0}


@pytest.fixture
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, len(FEATURES))), columns=FEATURES)
    y = (X["V1"] > 0).astype(int)
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": make_pipeline(LogisticRegression()).fit(X, y), "threshold": 0.5,
                 "features": FEATURES, "model_name": "test", "version": "test",
                 "amount_p99": 1000.0}, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_valid_prediction(client):
    body = client.post("/predict", json=VALID).json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["degraded"] is False


@pytest.mark.parametrize("payload", [
    {k: v for k, v in VALID.items() if k != "V3"},
    VALID | {"V3": None},
    VALID | {"V3": "abc"},
    VALID | {"Amount": -1},
    VALID | {"unknown": 1},
    [],
])
def test_malformed_payload_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity"])
def test_non_finite_rejected(client, token):
    import json
    raw = json.dumps(VALID).replace('"V3": 0.0', f'"V3": {token}')
    r = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_invalid_json_rejected(client):
    r = client.post("/predict", content="{bad", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_extreme_outlier_is_scored(client):
    r = client.post("/predict", json=VALID | {"Amount": 1e12, "V1": -1e9})
    assert r.status_code == 200
    assert 0 <= r.json()["fraud_probability"] <= 1


def test_fallback_when_scoring_fails(client, monkeypatch):
    def boom(_):
        raise RuntimeError("scoring failure")
    monkeypatch.setattr(app.state.bundle["pipeline"], "predict_proba", boom)
    body = client.post("/predict", json=VALID | {"Amount": 5000}).json()
    assert body["degraded"] is True and body["decision"] == "review"


def test_degraded_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.joblib"))
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=VALID).json()["decision"] == "approve"


def test_split_has_no_overlap():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(1000, len(FEATURES))), columns=FEATURES)
    df["Class"] = [1] * 100 + [0] * 900
    parts = split(clean(pd.concat([df, df.head(20)])))
    indices = [set(X.index) for X, _ in parts.values()]
    assert sum(map(len, indices)) == 1000 == len(set.union(*indices))
