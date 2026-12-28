import pytest
from fastapi.testclient import TestClient

from mobile_price.api import create_app
from mobile_price.config import Config
from mobile_price.data import load_train, split_features_target
from mobile_price.drift import DriftMonitor, build_reference

cfg = Config()
X, _ = split_features_target(load_train(cfg), cfg)
REFERENCE = build_reference(X, X.columns)


def feed(monitor, rows, imputed=()):
    for row in rows.to_dict(orient="records"):
        monitor.observe(row, imputed)
    return monitor.scores()


def test_training_like_traffic_is_not_drift():
    scores = feed(DriftMonitor(REFERENCE), X.sample(400, random_state=1))
    assert len(scores) == 20 and max(scores.values()) < 0.1


def test_shifted_ram_is_reported_as_drift_and_other_features_are_not():
    shifted = X.sample(400, random_state=1).assign(ram=lambda d: d["ram"] * 2)
    scores = feed(DriftMonitor(REFERENCE), shifted)
    assert scores["ram"] > 0.25
    assert scores["battery_power"] < 0.1


def test_small_samples_and_imputed_features_are_not_reported():
    assert feed(DriftMonitor(REFERENCE), X.head(50)) == {}
    assert "ram" not in feed(DriftMonitor(REFERENCE), X.head(300), imputed=["ram"])


@pytest.mark.skipif(not cfg.drift_reference_path.exists(), reason="run training first")
def test_metrics_expose_status_latency_buckets_and_drift():
    with TestClient(create_app(cfg)) as client:
        client.post("/predict/batch", json={"items": X.head(250).to_dict(orient="records")})
        client.post("/predict", json={"ram": -1})
        text = client.get("/metrics").text
    assert 'mobile_price_requests_total{path="/predict/batch",status="200"} 1.0' in text
    assert 'mobile_price_requests_total{path="/predict",status="422"} 1.0' in text
    assert "mobile_price_request_latency_seconds_bucket" in text
    assert 'mobile_price_feature_drift_psi{feature="ram"}' in text
