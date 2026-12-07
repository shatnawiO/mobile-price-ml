import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    root_dir: Path = ROOT
    data_dir: Path = ROOT / "data"
    artifacts_dir: Path = ROOT / "artifacts"
    train_file: str = "train.csv"
    test_file: str = "test.csv"
    target: str = "price_range"
    id_column: str = "id"
    seed: int = 42
    val_size: float = 0.2
    cv_folds: int = 5
    top_k_to_tune: int = 2
    min_val_accuracy: float = 0.90
    min_val_macro_f1: float = 0.90
    min_class_f1: float = 0.85
    mlflow_experiment_name: str = "mobile-price-classification"
    mlflow_model_name: str = "mobile-price-classifier"
    mlflow_tracking_uri: Optional[str] = None
    label_names: dict = field(default_factory=lambda: {
        0: "low cost",
        1: "medium cost",
        2: "high cost",
        3: "very high cost",
    })

    @property
    def train_path(self) -> Path:
        return self.data_dir / self.train_file

    @property
    def test_path(self) -> Path:
        return self.data_dir / self.test_file

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "best_model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"

    @property
    def results_path(self) -> Path:
        return self.artifacts_dir / "model_comparison.csv"

    @property
    def predictions_path(self) -> Path:
        return self.artifacts_dir / "predictions.csv"

    @property
    def plots_dir(self) -> Path:
        return self.artifacts_dir / "plots"

    @property
    def promotion_gate_path(self) -> Path:
        return self.artifacts_dir / "promotion_gate.json"

    @property
    def mlflow_db_path(self) -> Path:
        return self.root_dir / "mlflow.db"

    def get_mlflow_tracking_uri(self) -> str:
        env_uri = os.getenv("MLFLOW_TRACKING_URI")
        if env_uri:
            return env_uri
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        return f"sqlite:///{self.mlflow_db_path.as_posix()}"

    def ensure_dirs(self) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.plots_dir.mkdir(parents=True, exist_ok=True)
