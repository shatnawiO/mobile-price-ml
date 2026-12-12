import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config


def load_train(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(cfg.train_path)


def load_test(cfg: Config) -> pd.DataFrame:
    return pd.read_csv(cfg.test_path)


def split_features_target(df: pd.DataFrame, cfg: Config):
    return df.drop(columns=[cfg.target]), df[cfg.target]


def train_val_split(X, y, cfg: Config):
    return train_test_split(
        X, y, test_size=cfg.val_size, random_state=cfg.seed, stratify=y
    )


def data_summary(df: pd.DataFrame, cfg: Config) -> dict:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "class_counts": {int(k): int(v) for k, v in df[cfg.target].value_counts().sort_index().items()},
        "features": [c for c in df.columns if c != cfg.target],
    }
