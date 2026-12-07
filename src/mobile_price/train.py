import json

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from .config import Config
from .data import data_summary, load_train, split_features_target, train_val_split
from .gate import evaluate_promotion_gate, load_existing_metrics, write_promotion_report
from .models import get_models, get_param_grids
from .reporting import plot_confusion, plot_feature_importance, plot_model_comparison
from .tracking import log_training_run


def compare_models(X_train, y_train, X_val, y_val, cfg: Config) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    rows = []
    for name, model in get_models(cfg.seed).items():
        scores = cross_val_score(model, X_train, y_train, cv=cv)
        model.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, model.predict(X_val))
        rows.append({
            "model": name,
            "cv_mean": scores.mean(),
            "cv_std": scores.std(),
            "val_accuracy": val_acc,
        })
        print(f"{name}: CV {scores.mean():.4f} +- {scores.std():.4f} | val {val_acc:.4f}")
    return pd.DataFrame(rows).sort_values("val_accuracy", ascending=False).reset_index(drop=True)


def tune_top_models(results, X_train, y_train, X_val, y_val, cfg: Config) -> dict:
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    models = get_models(cfg.seed)
    grids = get_param_grids()
    tuned = {}
    for name in results["model"].head(cfg.top_k_to_tune):
        gs = GridSearchCV(models[name], grids[name], cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        val_acc = accuracy_score(y_val, gs.best_estimator_.predict(X_val))
        tuned[name] = {
            "estimator": gs.best_estimator_,
            "best_params": {k: (v if isinstance(v, (int, float, str, type(None))) else str(v))
                            for k, v in gs.best_params_.items()},
            "cv_score": float(gs.best_score_),
            "val_accuracy": float(val_acc),
        }
        print(f"{name}: tuned CV {gs.best_score_:.4f} | val {val_acc:.4f} | {gs.best_params_}")
    return tuned


def run_training(
    cfg: Config = None,
    enforce_gate: bool = True,
    track_mlflow: bool = True,
) -> dict:
    cfg = cfg or Config()
    cfg.ensure_dirs()
    baseline_metrics = load_existing_metrics(cfg)

    df = load_train(cfg)
    summary = data_summary(df, cfg)
    print("Data summary:", summary)

    X, y = split_features_target(df, cfg)
    X_train, X_val, y_train, y_val = train_val_split(X, y, cfg)

    results = compare_models(X_train, y_train, X_val, y_val, cfg)
    results.to_csv(cfg.results_path, index=False)
    plot_model_comparison(results, cfg.plots_dir / "model_comparison.png")

    tuned = tune_top_models(results, X_train, y_train, X_val, y_val, cfg)
    best_name = max(tuned, key=lambda k: tuned[k]["val_accuracy"])
    best = tuned[best_name]

    val_pred = best["estimator"].predict(X_val)
    report = classification_report(y_val, val_pred, output_dict=True)
    plot_confusion(y_val, val_pred, f"Confusion matrix - {best_name}", cfg.plots_dir / "confusion_matrix.png")
    plot_feature_importance(best["estimator"], X.columns, cfg.plots_dir / "feature_importance.png")

    metrics = {
        "data": summary,
        "best_model": best_name,
        "best_params": best["best_params"],
        "cv_score": best["cv_score"],
        "val_accuracy": best["val_accuracy"],
        "val_macro_f1": float(f1_score(y_val, val_pred, average="macro")),
        "classification_report": report,
        "all_models": results.to_dict(orient="records"),
        "note": "Final model is refit on all of train.csv; metrics come from the held-out validation split.",
    }

    gate_report = evaluate_promotion_gate(metrics, cfg, baseline_metrics=baseline_metrics)
    write_promotion_report(gate_report, cfg)
    print(f"Promotion gate: {gate_report['status']} (val_accuracy={gate_report['val_accuracy']:.4f})")

    final_model = clone(best["estimator"]).fit(X, y)

    if gate_report["passed"]:
        joblib.dump({"model": final_model, "features": list(X.columns), "label_names": cfg.label_names},
                    cfg.model_path)
        with open(cfg.metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Best model: {best_name} | val accuracy {best['val_accuracy']:.4f}")
        print(f"Saved model to {cfg.model_path}")

    if track_mlflow:
        run_id = log_training_run(cfg, metrics, gate_report, final_model, results, X.iloc[:5])
        if run_id:
            print(f"MLflow run logged: {run_id}")

    if enforce_gate and not gate_report["passed"]:
        failed = [c["name"] for c in gate_report["checks"] if not c["passed"]]
        raise RuntimeError(f"Promotion gate rejected candidate model. Failed checks: {failed}")

    return metrics
