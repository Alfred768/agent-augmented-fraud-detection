from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from fraud_detection.data.adapters import (
    IEEE_CIS_CATEGORICAL_PREFIX,
    IEEE_CIS_NUMERIC_PREFIX,
)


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

SUPPORTED_MODEL_CANDIDATES = (
    "logistic_regression",
    "hist_gradient_boosting",
    "hist_gradient_boosting_native",
    "random_forest",
    "lightgbm",
    "lightgbm_enriched",
)

DERIVED_NUMERIC_FEATURES = (
    "event_day_index",
    "amount_cents",
    "customer_amount_ratio_24h",
    "customer_amount_ratio_168h",
    "terminal_amount_ratio_24h",
    "uid_prior_count",
    "uid_prior_amount_mean",
    "uid_amount_ratio",
)


def resolve_feature_columns(
    frame: pd.DataFrame,
    *,
    labels: pd.Series | None = None,
    max_source_numeric_features: int | None = None,
) -> FeatureColumns:
    """Combine stable features with training-only screened source-native fields."""
    missing = set(DEFAULT_FEATURES.all) - set(frame.columns)
    if missing:
        raise ValueError(f"Model frame is missing required base features: {sorted(missing)}")
    source_numeric = sorted(
        column for column in frame.columns if column.startswith(IEEE_CIS_NUMERIC_PREFIX)
    )
    if max_source_numeric_features is not None:
        if max_source_numeric_features < 1:
            raise ValueError("max_source_numeric_features must be positive")
        if labels is None:
            raise ValueError("labels are required when screening source numeric features")
        source_numeric = _screen_numeric_features(
            frame,
            labels,
            source_numeric,
            maximum=max_source_numeric_features,
        )
    source_categorical = sorted(
        column for column in frame.columns if column.startswith(IEEE_CIS_CATEGORICAL_PREFIX)
    )
    return FeatureColumns(
        numeric=(*DEFAULT_FEATURES.numeric, *source_numeric),
        categorical=(*DEFAULT_FEATURES.categorical, *source_categorical),
    )


def _screen_numeric_features(
    frame: pd.DataFrame,
    labels: pd.Series,
    candidates: list[str],
    *,
    maximum: int,
) -> list[str]:
    """Rank wide numeric features on matured training rows without validation leakage."""
    label_values = labels.to_numpy(dtype=np.int8, copy=False)
    if len(label_values) != len(frame) or set(np.unique(label_values)) != {0, 1}:
        raise ValueError("Feature screening requires aligned binary training labels")
    fraud = label_values == 1
    legitimate = ~fraud
    ranked: list[tuple[float, str]] = []
    for column in candidates:
        values = frame[column].to_numpy(dtype=np.float32, na_value=np.nan, copy=False)
        finite = np.isfinite(values)
        missing_score = float("-inf")
        if finite.any() and (~finite).any():
            coverage = float(finite.mean())
            missing_score = abs(float(finite[fraud].mean() - finite[legitimate].mean())) / (
                np.sqrt(coverage * (1.0 - coverage)) + 1e-6
            )
        if finite.sum() < 2:
            value_score = float("-inf")
        else:
            fraud_values = values[fraud & finite]
            legitimate_values = values[legitimate & finite]
            if not len(fraud_values) or not len(legitimate_values):
                value_score = float("-inf")
            else:
                scale = float(np.nanstd(values[finite]))
                effect = abs(float(fraud_values.mean() - legitimate_values.mean()))
                coverage = float(finite.mean())
                value_score = effect / (scale + 1e-6) * np.sqrt(coverage)
        score = max(value_score, missing_score)
        ranked.append((score, column))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [column for _, column in ranked[:maximum]]


def add_point_in_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy(deep=False)
    result["event_time"] = pd.to_datetime(result["event_time"], utc=True)
    result["event_hour"] = result["event_time"].dt.hour
    result["event_day_index"] = (
        (result["event_time"] - result["event_time"].min()).dt.total_seconds() / 86_400.0
    ).astype(np.float32)
    result["amount_cents"] = (result["amount"] - np.floor(result["amount"])).astype(np.float32)
    for name, prior_mean in (
        ("customer_amount_ratio_24h", "customer_prior_amount_mean_24h"),
        ("customer_amount_ratio_168h", "customer_prior_amount_mean_168h"),
        ("terminal_amount_ratio_24h", "terminal_prior_amount_mean_24h"),
    ):
        denominator = result[prior_mean].replace(0, np.nan)
        result[name] = (
            (result["amount"] / denominator).replace([np.inf, -np.inf], np.nan).astype(np.float32)
        )
    uid_fields = {"ieee_num_card1", "ieee_num_addr1", "ieee_num_d1"}
    if uid_fields.issubset(result.columns):
        # D1 is a source-relative account-age proxy. The anchor approximates the
        # stable client key used by competition solutions, without treating it as
        # a verified person or exposing the key itself to the model.
        absolute_day = (
            result["event_time"] - pd.Timestamp("1970-01-01", tz="UTC")
        ).dt.total_seconds() / 86_400.0
        uid_rows = pd.DataFrame(
            {
                "card1": result["ieee_num_card1"],
                "addr1": result["ieee_num_addr1"],
                "anchor": np.floor(absolute_day - result["ieee_num_d1"]),
                "amount": result["amount"],
            },
            index=result.index,
        )
        valid = uid_rows[["card1", "addr1", "anchor"]].notna().all(axis=1)
        grouped = uid_rows.loc[valid].groupby(["card1", "addr1", "anchor"], sort=False)
        counts = grouped.cumcount()
        prior_sum = grouped["amount"].cumsum() - uid_rows.loc[valid, "amount"]
        prior_mean = prior_sum.div(counts.replace(0, np.nan))
        result["uid_prior_count"] = np.zeros(len(result), dtype=np.int32)
        result.loc[valid, "uid_prior_count"] = counts.astype(np.int32)
        result["uid_prior_amount_mean"] = np.nan
        result.loc[valid, "uid_prior_amount_mean"] = prior_mean.astype(np.float32)
        result["uid_amount_ratio"] = (
            (result["amount"] / result["uid_prior_amount_mean"].replace(0, np.nan))
            .replace([np.inf, -np.inf], np.nan)
            .astype(np.float32)
        )
    else:
        for name in ("uid_prior_count", "uid_prior_amount_mean", "uid_amount_ratio"):
            result[name] = np.nan
    return result


def build_baseline_pipeline(
    *,
    candidate_name: str = "hist_gradient_boosting",
    random_state: int = 2026,
    max_iter: int = 500,
    learning_rate: float = 0.03,
    max_leaf_nodes: int = 31,
    l2_regularization: float = 1.0,
    random_forest_n_estimators: int = 160,
    random_forest_max_depth: int = 18,
    random_forest_min_samples_leaf: int = 20,
    random_forest_n_jobs: int = 1,
    lightgbm_n_jobs: int = 1,
    lightgbm_class_weight: str | None = "balanced",
    lightgbm_min_child_samples: int = 50,
    lightgbm_max_bin: int = 127,
    lightgbm_colsample_bytree: float = 0.8,
    lightgbm_subsample: float = 1.0,
    lightgbm_subsample_freq: int = 0,
    lightgbm_reg_alpha: float = 0.0,
    features: FeatureColumns = DEFAULT_FEATURES,
) -> Pipeline:
    if candidate_name not in SUPPORTED_MODEL_CANDIDATES:
        raise ValueError(
            f"Unsupported model candidate {candidate_name!r}; "
            f"choose one of {list(SUPPORTED_MODEL_CANDIDATES)}"
        )
    # HGB can learn from missingness directly. Keep the old imputed variant as a
    # control so chronological validation, not an assumption, decides whether it helps.
    numeric_steps: list[tuple[str, object]] = (
        []
        if candidate_name == "hist_gradient_boosting_native"
        or candidate_name.startswith("lightgbm")
        else [("imputer", SimpleImputer(strategy="median", add_indicator=False))]
    )
    if candidate_name == "logistic_regression":
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps) if numeric_steps else "passthrough"
    if candidate_name == "logistic_regression":
        categorical_encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            min_frequency=50,
            max_categories=64,
            dtype=np.float32,
        )
    else:
        categorical_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            encoded_missing_value=-1,
            dtype=np.float32,
        )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", categorical_encoder),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, list(features.numeric)),
            ("categorical", categorical_pipeline, list(features.categorical)),
        ],
        remainder="drop",
    )
    if candidate_name == "logistic_regression":
        classifier = LogisticRegression(
            class_weight="balanced",
            max_iter=max_iter,
            random_state=random_state,
        )
    elif candidate_name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=random_forest_n_estimators,
            max_depth=random_forest_max_depth,
            min_samples_leaf=random_forest_min_samples_leaf,
            class_weight="balanced_subsample",
            max_features="sqrt",
            n_jobs=random_forest_n_jobs,
            random_state=random_state,
        )
    elif candidate_name.startswith("lightgbm"):
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(
            n_estimators=max_iter,
            learning_rate=learning_rate,
            num_leaves=max_leaf_nodes,
            reg_lambda=l2_regularization,
            reg_alpha=lightgbm_reg_alpha,
            min_child_samples=lightgbm_min_child_samples,
            max_bin=lightgbm_max_bin,
            colsample_bytree=lightgbm_colsample_bytree,
            subsample=lightgbm_subsample,
            subsample_freq=lightgbm_subsample_freq,
            class_weight=lightgbm_class_weight,
            n_jobs=lightgbm_n_jobs,
            verbosity=-1,
            random_state=random_state,
        )
    else:
        classifier = HistGradientBoostingClassifier(
            learning_rate=learning_rate,
            max_iter=max_iter,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            class_weight="balanced",
            # The automatic internal holdout is random for large datasets. The
            # outer workflow already owns chronological validation/calibration.
            early_stopping=False,
            random_state=random_state,
        )
    return Pipeline([("preprocess", preprocessing), ("classifier", classifier)])


@dataclass
class CalibratedFraudModel:
    """Joblib-safe wrapper for chronological Platt calibration."""

    estimator: Pipeline
    calibrator: LogisticRegression
    features: FeatureColumns = DEFAULT_FEATURES

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.estimator.predict_proba(frame[self.features.all])[:, 1].reshape(-1, 1)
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
    return CalibratedFraudModel(
        estimator=estimator,
        calibrator=calibrator,
        features=features,
    )


def predict_fraud_probability(
    model: Pipeline | CalibratedFraudModel, frame: pd.DataFrame
) -> np.ndarray:
    return model.predict_proba(frame)[:, 1]
