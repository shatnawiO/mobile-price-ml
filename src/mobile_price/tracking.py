"""MLflow experiment tracking and Model Registry promotion helper."""

import logging
from typing import Optional

import pandas as pd

from .config import Config

logger = logging.getLogger(__name__)


def log_training_run(
    cfg: Config,
    metrics: dict,
    gate_report: dict,
    final_model,
    comparison_df: pd.DataFrame,
    sample_input: pd.DataFrame,
) -> Optional[str]:
    """Log training parameters, metrics, artifacts, and register promoted model in MLflow."""
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning("mlflow is not installed; skipping MLflow tracking.")
        return None

    mlflow.set_tracking_uri(cfg.get_mlflow_tracking_uri())
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    run_name = f"{metrics['best_model']}-seed-{cfg.seed}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "best_model": metrics["best_model"],
            "seed": cfg.seed,
            "val_size": cfg.val_size,
            "cv_folds": cfg.cv_folds,
            "top_k_to_tune": cfg.top_k_to_tune,
            "train_rows": metrics["data"]["rows"],
            "n_features": len(metrics["data"]["features"]),
            **{f"param_{k}": v for k, v in metrics["best_params"].items()},
        })

        log_metrics = {
            "cv_score": float(metrics["cv_score"]),
            "val_accuracy": float(metrics["val_accuracy"]),
            "val_macro_f1": float(metrics["val_macro_f1"]),
            "promotion_passed": 1.0 if gate_report["passed"] else 0.0,
        }
        report = metrics.get("classification_report", {})
        for cls_id in sorted(cfg.label_names):
            cls_key = str(cls_id)
            if cls_key in report:
                log_metrics[f"class_{cls_key}_f1"] = float(report[cls_key]["f1-score"])
        mlflow.log_metrics(log_metrics)

        for row in comparison_df.to_dict(orient="records"):
            with mlflow.start_run(run_name=f"candidate-{row['model']}", nested=True):
                mlflow.log_param("candidate_model", row["model"])
                mlflow.log_metrics({
                    "cv_mean": float(row["cv_mean"]),
                    "cv_std": float(row["cv_std"]),
                    "val_accuracy": float(row["val_accuracy"]),
                })

        mlflow.set_tag("promotion_status", gate_report["status"])

        for artifact_path in (
            cfg.metrics_path,
            cfg.results_path,
            cfg.promotion_gate_path,
            cfg.plots_dir / "model_comparison.png",
            cfg.plots_dir / "confusion_matrix.png",
            cfg.plots_dir / "feature_importance.png",
        ):
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path))

        signature = infer_signature(sample_input, final_model.predict(sample_input))
        model_info = mlflow.sklearn.log_model(
            sk_model=final_model,
            name="model",
            signature=signature,
            input_example=sample_input.iloc[:2],
        )

        if gate_report["passed"]:
            mv = mlflow.register_model(model_info.model_uri, cfg.mlflow_model_name)
            client = MlflowClient()
            client.set_registered_model_alias(cfg.mlflow_model_name, "champion", mv.version)
            client.set_model_version_tag(
                cfg.mlflow_model_name,
                mv.version,
                "promotion_status",
                "promoted",
            )
            mlflow.set_tag("registered_model_version", str(mv.version))

        return run.info.run_id
