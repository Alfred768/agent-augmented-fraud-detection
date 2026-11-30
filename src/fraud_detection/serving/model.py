from __future__ import annotations

from pathlib import Path
from typing import Protocol

import joblib
import pandas as pd

from fraud_detection.models.traditional import predict_fraud_probability


class TraditionalRiskModel(Protocol):
    model_version: str

    def predict_score(self, features: pd.DataFrame) -> float: ...


class JoblibTraditionalRiskModel:
    def __init__(self, artifact_path: str | Path, model_version: str) -> None:
        path = Path(artifact_path)
        if not path.exists():
            raise FileNotFoundError(f"Traditional model artifact not found: {path}")
        self.model = joblib.load(path)
        self.model_version = model_version

    def predict_score(self, features: pd.DataFrame) -> float:
        return float(predict_fraud_probability(self.model, features)[0])

