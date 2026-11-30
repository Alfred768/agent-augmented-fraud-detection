from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass(frozen=True)
class FeatureColumns:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def all(self) -> list[str]:
        return [*self.numeric, *self.categorical]


DEFAULT_FEATURES = FeatureColumns(
    numeric=(
        "amount",
        "event_hour",
        "customer_prior_count_1h",
        "customer_prior_amount_sum_1h",
        "customer_prior_amount_mean_1h",
        "customer_prior_count_24h",
        "customer_prior_amount_sum_24h",
        "customer_prior_amount_mean_24h",
        "customer_prior_count_168h",
        "customer_prior_amount_sum_168h",
        "customer_prior_amount_mean_168h",
        "terminal_prior_count_24h",
        "terminal_prior_amount_sum_24h",
        "terminal_prior_amount_mean_24h",
        "customer_seconds_since_previous",
    ),
    categorical=(
        "merchant_category",
        "channel",
        "country",
        "customer_prior_last_country",
    ),
)


def add_point_in_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["event_time"] = pd.to_datetime(result["event_time"], utc=True)
    result["event_hour"] = result["event_time"].dt.hour
    return result


def build_baseline_pipeline(
    *,
    random_state: int = 2026,
    max_iter: int = 500,
    learning_rate: float = 0.03,
    max_leaf_nodes: int = 31,
    l2_regularization: float = 1.0,
    features: FeatureColumns = DEFAULT_FEATURES,
) -> Pipeline:
    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=2),
            ),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(features.numeric)),
            ("categorical", categorical_pipeline, list(features.categorical)),
        ],
        remainder="drop",
    )
    classifier = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        l2_regularization=l2_regularization,
        class_weight="balanced",
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocessing), ("classifier", classifier)])


@dataclass
class CalibratedFraudModel:
    """Joblib-safe wrapper for chronological Platt calibration."""

    estimator: Pipeline
    calibrator: LogisticRegression

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict_proba(frame)[:, 1].reshape(-1, 1)
        calibrated = self.calibrator.predict_proba(raw)[:, 1]
        return np.column_stack([1.0 - calibrated, calibrated])


def fit_platt_calibrator(
    estimator: Pipeline,
    calibration_frame: pd.DataFrame,
    *,
    features: FeatureColumns = DEFAULT_FEATURES,
) -> CalibratedFraudModel:
    labels = calibration_frame["is_fraud"].astype(int)
    if labels.nunique() != 2:
        raise ValueError("Calibration window must contain both fraud and legitimate outcomes")
    raw = estimator.predict_proba(calibration_frame[features.all])[:, 1].reshape(-1, 1)
    calibrator = LogisticRegression(random_state=2026)
    calibrator.fit(raw, labels)
    return CalibratedFraudModel(estimator=estimator, calibrator=calibrator)


def predict_fraud_probability(
    model: Pipeline | CalibratedFraudModel, frame: pd.DataFrame
) -> np.ndarray:
    return model.predict_proba(frame)[:, 1]

