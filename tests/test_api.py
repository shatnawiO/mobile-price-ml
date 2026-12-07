import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from fastapi.testclient import TestClient

from mobile_price.api import create_app
from mobile_price.config import Config

SAMPLE_PHONE = {
    "battery_power": 1043,
    "blue": 1,
    "clock_speed": 1.8,
    "dual_sim": 1,
    "fc": 14,
    "four_g": 0,
    "int_memory": 5,
    "m_dep": 0.1,
    "mobile_wt": 193,
    "n_cores": 3,
    "pc": 16,
    "px_height": 226,
    "px_width": 1412,
    "ram": 3476,
    "sc_h": 12,
    "sc_w": 7,
    "talk_time": 2,
    "three_g": 0,
    "touch_screen": 1,
    "wifi": 0,
}


@pytest.fixture()
def client():
    app = create_app(Config())
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client):
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["service"] == "mobile-price-classifier"
    assert body["health"] == "/health"


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_ready_endpoint_when_loaded(client):
    res = client.get("/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ready"
    assert body["model_loaded"] is True


def test_ready_endpoint_503_when_model_missing(tmp_path):
    cfg = Config(artifacts_dir=tmp_path / "empty_artifacts")
    app = create_app(cfg)
    with TestClient(app) as test_client:
        res = test_client.get("/ready")
        assert res.status_code == 503


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_model_info_endpoint(client):
    res = client.get("/model-info")
    assert res.status_code == 200
    body = res.json()
    assert len(body["features"]) == 20
    assert set(body["label_names"].keys()) == {"0", "1", "2", "3"}


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_predict_endpoint_valid_payload(client):
    res = client.post("/predict", json=SAMPLE_PHONE)
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] in {0, 1, 2, 3}
    assert body["label"] in {"low cost", "medium cost", "high cost", "very high cost"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert body["latency_ms"] >= 0.0


def test_predict_endpoint_invalid_range_returns_422(client):
    bad_payload = {**SAMPLE_PHONE, "ram": -100, "wifi": 2}
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422


def test_predict_endpoint_missing_field_returns_422(client):
    bad_payload = {k: v for k, v in SAMPLE_PHONE.items() if k != "ram"}
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_predict_batch_endpoint(client):
    low_phone = {**SAMPLE_PHONE, "ram": 300, "battery_power": 520}
    res = client.post("/predict/batch", json={"items": [SAMPLE_PHONE, low_phone]})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["prediction"] > body["predictions"][1]["prediction"]


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_metrics_endpoint_prometheus_format(client):
    client.post("/predict", json=SAMPLE_PHONE)
    res = client.get("/metrics")
    assert res.status_code == 200
    assert "mobile_price_requests_total" in res.text
    assert "mobile_price_predictions_total" in res.text
