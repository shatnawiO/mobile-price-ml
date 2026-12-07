import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from mobile_price.config import Config
from mobile_price.data import data_summary, load_test, load_train, split_features_target
from mobile_price.gate import evaluate_promotion_gate
from mobile_price.models import get_models, get_param_grids
from mobile_price.predict import load_model, predict_dataframe, predict_one


def test_train_data_shape():
    cfg = Config()
    df = load_train(cfg)
    assert cfg.target in df.columns
    assert df.shape[0] == 2000
    assert df.isna().sum().sum() == 0


def test_class_balance():
    cfg = Config()
    summary = data_summary(load_train(cfg), cfg)
    assert set(summary["class_counts"]) == {0, 1, 2, 3}
    assert all(count == 500 for count in summary["class_counts"].values())


def test_test_file_has_same_features():
    cfg = Config()
    X, _ = split_features_target(load_train(cfg), cfg)
    test = load_test(cfg)
    assert set(X.columns).issubset(set(test.columns))


def test_models_and_param_grids_keys_match():
    cfg = Config()
    assert set(get_models(cfg.seed).keys()) == set(get_param_grids().keys())


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_predict_one_returns_label():
    cfg = Config()
    row = load_train(cfg).drop(columns=[cfg.target]).iloc[0].to_dict()
    out = predict_one(row, load_model(cfg.model_path))
    assert out["prediction"] in {0, 1, 2, 3}
    assert out["label"] in cfg.label_names.values()
    prob_sum = sum(out[f"prob_{i}"] for i in range(4))
    assert prob_sum == pytest.approx(1.0, abs=1e-4)


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_predict_one_missing_feature_raises():
    cfg = Config()
    row = load_train(cfg).drop(columns=[cfg.target, "ram"]).iloc[0].to_dict()
    with pytest.raises(ValueError, match="Missing features"):
        predict_one(row, load_model(cfg.model_path))


@pytest.mark.skipif(not Config().model_path.exists(), reason="run training first")
def test_predict_dataframe_probabilities():
    cfg = Config()
    rows = load_train(cfg).drop(columns=[cfg.target]).iloc[:5]
    out = predict_dataframe(rows, load_model(cfg.model_path))
    assert len(out) == 5
    for col in ["prediction", "label", "prob_0", "prob_1", "prob_2", "prob_3"]:
        assert col in out.columns


def test_promotion_gate_passes_valid_metrics():
    cfg = Config()
    metrics = {
        "best_model": "Logistic Regression",
        "cv_score": 0.96,
        "val_accuracy": 0.975,
        "val_macro_f1": 0.975,
        "classification_report": {
            "0": {"f1-score": 0.98},
            "1": {"f1-score": 0.97},
            "2": {"f1-score": 0.965},
            "3": {"f1-score": 0.98},
        },
    }
    report = evaluate_promotion_gate(metrics, cfg, baseline_metrics={"val_accuracy": 0.97})
    assert report["passed"] is True
    assert report["status"] == "PROMOTED"


def test_promotion_gate_rejects_low_accuracy():
    cfg = Config()
    metrics = {
        "best_model": "KNN",
        "cv_score": 0.52,
        "val_accuracy": 0.5175,
        "val_macro_f1": 0.51,
        "classification_report": {
            "0": {"f1-score": 0.60},
            "1": {"f1-score": 0.45},
            "2": {"f1-score": 0.45},
            "3": {"f1-score": 0.54},
        },
    }
    report = evaluate_promotion_gate(metrics, cfg)
    assert report["passed"] is False
    assert report["status"] == "REJECTED"


def test_promotion_gate_rejects_regression():
    cfg = Config()
    metrics = {
        "best_model": "Logistic Regression",
        "cv_score": 0.94,
        "val_accuracy": 0.94,
        "val_macro_f1": 0.94,
        "classification_report": {
            "0": {"f1-score": 0.94},
            "1": {"f1-score": 0.94},
            "2": {"f1-score": 0.94},
            "3": {"f1-score": 0.94},
        },
    }
    report = evaluate_promotion_gate(metrics, cfg, baseline_metrics={"val_accuracy": 0.975})
    assert report["passed"] is False
    assert report["status"] == "REJECTED"
