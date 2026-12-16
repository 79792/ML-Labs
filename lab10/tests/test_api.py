"""API tests with FastAPI's TestClient (model loaded once per test session)."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lab10.app.main import app
from lab10.app.preprocess import load_config, normalize

CFG = load_config()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def valid_image():
    data = np.load(Path(CFG["_root"]) / CFG["test_set_path"])
    return normalize(data["images"][0], CFG).tolist(), int(data["labels"][0])


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["input_shape"] == [1, 28, 28]


def test_predict_valid(client):
    img, _ = valid_image()
    r = client.post("/predict", json={"image": img})
    assert r.status_code == 200
    b = r.json()
    assert len(b["probabilities"]) == 10
    assert sum(b["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert 0 <= b["predicted_class"] < 10
    assert b["label"] == CFG["labels"][b["predicted_class"]]
    assert b["confidence"] == pytest.approx(max(b["probabilities"]))


@pytest.mark.parametrize("payload,needle", [
    ({"image": np.zeros((10, 10)).tolist()}, "shape"),
    ({"image": np.full((28, 28), 200.0).tolist()}, "normalized"),
    ({"image": [["x"] * 28] * 28}, "number"),
    ({"img": []}, "invalid request body"),
])
def test_predict_bad_input_returns_400(client, payload, needle):
    r = client.post("/predict", json=payload)
    assert r.status_code == 400
    assert needle in r.json()["detail"]


def test_requests_are_logged(client, tmp_logs):
    log = Path(tmp_logs) / "requests.jsonl"
    before = len(log.read_text().splitlines()) if log.exists() else 0
    img, _ = valid_image()
    client.post("/predict", json={"image": img})
    lines = log.read_text().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    assert set(rec) >= {"time", "input_hash", "prediction", "confidence", "latency_ms"}
