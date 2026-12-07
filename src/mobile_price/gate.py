"""Model promotion gate checks for automated MLflow/CI promotion."""

import json
from datetime import datetime, timezone
from typing import Optional

from .config import Config


def evaluate_promotion_gate(
    metrics: dict,
    cfg: Config,
    baseline_metrics: Optional[dict] = None,
) -> dict:
    """Evaluate candidate model metrics against quality and non-regression gates."""
    val_accuracy = float(metrics["val_accuracy"])
    val_macro_f1 = float(metrics["val_macro_f1"])
    report = metrics.get("classification_report", {})

    checks = [
        {
            "name": "min_val_accuracy",
            "passed": val_accuracy >= cfg.min_val_accuracy,
            "actual": round(val_accuracy, 6),
            "threshold": cfg.min_val_accuracy,
        },
        {
            "name": "min_val_macro_f1",
            "passed": val_macro_f1 >= cfg.min_val_macro_f1,
            "actual": round(val_macro_f1, 6),
            "threshold": cfg.min_val_macro_f1,
        },
    ]

    for cls_id in sorted(cfg.label_names):
        cls_key = str(cls_id)
        cls_f1 = float(report.get(cls_key, {}).get("f1-score", 0.0))
        checks.append({
            "name": f"min_class_{cls_key}_f1",
            "passed": cls_f1 >= cfg.min_class_f1,
            "actual": round(cls_f1, 6),
            "threshold": cfg.min_class_f1,
        })

    if baseline_metrics and "val_accuracy" in baseline_metrics:
        baseline_acc = float(baseline_metrics["val_accuracy"])
        checks.append({
            "name": "non_regression_val_accuracy",
            "passed": val_accuracy >= baseline_acc,
            "actual": round(val_accuracy, 6),
            "threshold": round(baseline_acc, 6),
        })

    passed = all(c["passed"] for c in checks)
    return {
        "passed": passed,
        "status": "PROMOTED" if passed else "REJECTED",
        "candidate_model": metrics.get("best_model"),
        "val_accuracy": round(val_accuracy, 6),
        "val_macro_f1": round(val_macro_f1, 6),
        "cv_score": round(float(metrics.get("cv_score", 0.0)), 6),
        "checks": checks,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def write_promotion_report(report: dict, cfg: Config) -> None:
    """Persist the promotion gate result using Config paths."""
    cfg.ensure_dirs()
    with open(cfg.promotion_gate_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def load_existing_metrics(cfg: Config) -> Optional[dict]:
    """Load previously saved metrics as baseline if present."""
    if not cfg.metrics_path.exists():
        return None
    with open(cfg.metrics_path, encoding="utf-8") as f:
        return json.load(f)
