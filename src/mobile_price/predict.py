import joblib
import pandas as pd

from .config import Config


def load_model(path=None) -> dict:
    cfg = Config()
    return joblib.load(path or cfg.model_path)


def predict_dataframe(df: pd.DataFrame, bundle: dict = None) -> pd.DataFrame:
    bundle = bundle or load_model()
    X = df[bundle["features"]]
    model = bundle["model"]
    pred = model.predict(X)
    out = pd.DataFrame({"prediction": pred})
    out["label"] = out["prediction"].map(bundle["label_names"])
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        for i, cls in enumerate(model.classes_):
            out[f"prob_{cls}"] = proba[:, i]
    return out


def predict_one(features: dict, bundle: dict = None) -> dict:
    bundle = bundle or load_model()
    missing = [c for c in bundle["features"] if c not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    row = pd.DataFrame([{c: features[c] for c in bundle["features"]}])
    return predict_dataframe(row, bundle).iloc[0].to_dict()


def predict_file(csv_path=None, output_path=None, cfg: Config = None) -> pd.DataFrame:
    cfg = cfg or Config()
    csv_path = csv_path or cfg.test_path
    output_path = output_path or cfg.predictions_path
    df = pd.read_csv(csv_path)
    result = predict_dataframe(df, load_model(cfg.model_path))
    if cfg.id_column in df.columns:
        result.insert(0, cfg.id_column, df[cfg.id_column].values)
    result.to_csv(output_path, index=False)
    return result
