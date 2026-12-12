"""FastAPI inference service for mobile price classification."""

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .config import Config
from .predict import load_model, predict_dataframe, predict_one


class PhoneFeatures(BaseModel):
    """Input hardware specifications for a single mobile phone."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    battery_power: int = Field(..., ge=200, le=10000, description="Battery capacity (mAh)")
    blue: int = Field(..., ge=0, le=1, description="Bluetooth support (0/1)")
    clock_speed: float = Field(..., ge=0.1, le=5.0, description="Processor speed (GHz)")
    dual_sim: int = Field(..., ge=0, le=1, description="Dual SIM support (0/1)")
    fc: int = Field(..., ge=0, le=100, description="Front camera megapixels")
    four_g: int = Field(..., ge=0, le=1, description="4G support (0/1)")
    int_memory: int = Field(..., ge=1, le=2048, description="Internal memory (GB)")
    m_dep: float = Field(..., ge=0.05, le=2.0, description="Mobile depth (cm)")
    mobile_wt: int = Field(..., ge=40, le=500, description="Mobile weight (g)")
    n_cores: int = Field(..., ge=1, le=32, description="Number of processor cores")
    pc: int = Field(..., ge=0, le=250, description="Primary camera megapixels")
    px_height: int = Field(..., ge=0, le=5000, description="Pixel resolution height")
    px_width: int = Field(..., ge=100, le=5000, description="Pixel resolution width")
    ram: int = Field(..., ge=128, le=32768, description="RAM (MB)")
    sc_h: int = Field(..., ge=1, le=40, description="Screen height (cm)")
    sc_w: int = Field(..., ge=0, le=40, description="Screen width (cm)")
    talk_time: int = Field(..., ge=1, le=100, description="Longest battery talk time (hours)")
    three_g: int = Field(..., ge=0, le=1, description="3G support (0/1)")
    touch_screen: int = Field(..., ge=0, le=1, description="Touch screen support (0/1)")
    wifi: int = Field(..., ge=0, le=1, description="WiFi support (0/1)")


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probabilities: Dict[str, float]
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    items: List[PhoneFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    count: int
    latency_ms: float


class _ServiceMetrics:
    """Thread-safe in-memory request and prediction counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.latency_sum = 0.0
        self.latency_count = 0
        self.predictions_by_label: Dict[str, int] = {}

    def record_prediction(self, label: str, latency_seconds: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.latency_sum += latency_seconds
            self.latency_count += 1
            self.predictions_by_label[label] = self.predictions_by_label.get(label, 0) + 1

    def record_batch(self, labels: List[str], latency_seconds: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.latency_sum += latency_seconds
            self.latency_count += 1
            for label in labels:
                self.predictions_by_label[label] = self.predictions_by_label.get(label, 0) + 1

    def record_error(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.errors_total += 1

    def to_prometheus(self) -> str:
        with self._lock:
            lines = [
                "# HELP mobile_price_requests_total Total prediction HTTP requests.",
                "# TYPE mobile_price_requests_total counter",
                f"mobile_price_requests_total {self.requests_total}",
                "# HELP mobile_price_prediction_errors_total Total failed prediction requests.",
                "# TYPE mobile_price_prediction_errors_total counter",
                f"mobile_price_prediction_errors_total {self.errors_total}",
                "# HELP mobile_price_request_latency_seconds Total request latency in seconds.",
                "# TYPE mobile_price_request_latency_seconds summary",
                f"mobile_price_request_latency_seconds_sum {self.latency_sum:.6f}",
                f"mobile_price_request_latency_seconds_count {self.latency_count}",
                "# HELP mobile_price_predictions_total Predicted mobile price labels.",
                "# TYPE mobile_price_predictions_total counter",
            ]
            for label, count in sorted(self.predictions_by_label.items()):
                lines.append(f'mobile_price_predictions_total{{label="{label}"}} {count}')
        return "\n".join(lines) + "\n"


def _extract_probabilities(row: dict, label_names: dict) -> Dict[str, float]:
    probs: Dict[str, float] = {}
    for cls_id, label_name in label_names.items():
        key = f"prob_{cls_id}"
        if key in row:
            probs[str(label_name)] = round(float(row[key]), 6)
    return probs


def _load_json_if_exists(path) -> Optional[dict]:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def _load_runtime_artifacts(app: FastAPI, cfg: Config) -> None:
    app.state.bundle = load_model(cfg.model_path) if cfg.model_path.exists() else None
    app.state.metrics_meta = _load_json_if_exists(cfg.metrics_path)
    app.state.gate_meta = _load_json_if_exists(cfg.promotion_gate_path)


def create_app(cfg: Optional[Config] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = cfg or Config()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _load_runtime_artifacts(application, cfg)
        yield

    application = FastAPI(
        title="Mobile Price Classification Service",
        description="Production ML service classifying mobile phones into 4 price tiers (0-3).",
        version=os.getenv("APP_VERSION", "1.0.0"),
        lifespan=lifespan,
    )
    application.state.cfg = cfg
    application.state.bundle = None
    application.state.metrics_meta = None
    application.state.gate_meta = None
    application.state.telemetry = _ServiceMetrics()

    def _require_bundle() -> dict:
        if application.state.bundle is None:
            _load_runtime_artifacts(application, cfg)
        if application.state.bundle is None:
            application.state.telemetry.record_error()
            raise HTTPException(
                status_code=503,
                detail="Model artifact not loaded. Run training before serving predictions.",
            )
        return application.state.bundle

    @application.get("/", tags=["service"])
    def root() -> dict:
        return {
            "service": "mobile-price-classifier",
            "version": application.version,
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
        }

    @application.get("/health", tags=["probes"])
    def health() -> dict:
        return {"status": "ok"}

    @application.get("/ready", tags=["probes"])
    def ready() -> dict:
        if application.state.bundle is None:
            _load_runtime_artifacts(application, cfg)
        if application.state.bundle is None:
            raise HTTPException(status_code=503, detail="Model artifact unavailable")
        meta = application.state.metrics_meta or {}
        return {
            "status": "ready",
            "model_loaded": True,
            "best_model": meta.get("best_model"),
            "val_accuracy": meta.get("val_accuracy"),
        }

    @application.get("/model-info", tags=["service"])
    def model_info() -> dict:
        bundle = _require_bundle()
        meta = application.state.metrics_meta or {}
        gate = application.state.gate_meta or {}
        return {
            "version": application.version,
            "best_model": meta.get("best_model"),
            "best_params": meta.get("best_params"),
            "val_accuracy": meta.get("val_accuracy"),
            "val_macro_f1": meta.get("val_macro_f1"),
            "features": bundle["features"],
            "label_names": {str(k): v for k, v in bundle["label_names"].items()},
            "promotion_gate": {
                "status": gate.get("status"),
                "passed": gate.get("passed"),
            },
        }

    @application.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(payload: PhoneFeatures) -> PredictionResponse:
        bundle = _require_bundle()
        start = time.perf_counter()
        result = predict_one(payload.model_dump(), bundle)
        elapsed = time.perf_counter() - start
        label = str(result["label"])
        application.state.telemetry.record_prediction(label, elapsed)
        return PredictionResponse(
            prediction=int(result["prediction"]),
            label=label,
            probabilities=_extract_probabilities(result, bundle["label_names"]),
            latency_ms=round(elapsed * 1000.0, 3),
        )

    @application.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        bundle = _require_bundle()
        start = time.perf_counter()
        df = pd.DataFrame([item.model_dump() for item in payload.items])
        df_out = predict_dataframe(df, bundle)
        elapsed = time.perf_counter() - start
        per_item_ms = round((elapsed * 1000.0) / len(df_out), 3)

        predictions = []
        labels = []
        for row in df_out.to_dict(orient="records"):
            label = str(row["label"])
            labels.append(label)
            predictions.append(
                PredictionResponse(
                    prediction=int(row["prediction"]),
                    label=label,
                    probabilities=_extract_probabilities(row, bundle["label_names"]),
                    latency_ms=per_item_ms,
                )
            )
        application.state.telemetry.record_batch(labels, elapsed)
        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            latency_ms=round(elapsed * 1000.0, 3),
        )

    @application.get("/metrics", tags=["observability"])
    def metrics() -> Response:
        return Response(
            content=application.state.telemetry.to_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    return application


app = create_app()
