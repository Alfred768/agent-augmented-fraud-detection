import numpy as np
import pandas as pd
import pytest

from fraud_detection.cli import _expanding_oof_scores, _split_manifest
from fraud_detection.features.temporal import chronological_split
from fraud_detection.models.traditional import (
    DEFAULT_FEATURES,
    SUPPORTED_MODEL_CANDIDATES,
    add_point_in_time_features,
    build_baseline_pipeline,
    resolve_feature_columns,
)


def _training_frame(rows: int = 80) -> tuple[pd.DataFrame, np.ndarray]:
    index = np.arange(rows)
    data: dict[str, object] = {name: (index % 7).astype(float) for name in DEFAULT_FEATURES.numeric}
    data.update(
        {name: np.where(index % 2, "group-a", "group-b") for name in DEFAULT_FEATURES.categorical}
    )
    labels = (index % 5 == 0).astype(int)
    return pd.DataFrame(data), labels


@pytest.mark.parametrize("candidate_name", SUPPORTED_MODEL_CANDIDATES)
def test_model_candidates_fit_and_score(candidate_name: str) -> None:
    if candidate_name.startswith("lightgbm"):
        pytest.importorskip("lightgbm")
    features, labels = _training_frame()
    model = build_baseline_pipeline(
        candidate_name=candidate_name,
        max_iter=20,
        random_forest_n_estimators=8,
        random_forest_max_depth=4,
        random_forest_min_samples_leaf=2,
    )
    model.fit(features, labels)
    scores = model.predict_proba(features.iloc[:5])[:, 1]
    assert scores.shape == (5,)
    assert np.isfinite(scores).all()


def test_uid_history_features_use_only_prior_rows() -> None:
    frame = pd.DataFrame({
        "event_time": pd.to_datetime([
            "2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z",
            "2025-01-02T00:00:00Z",
        ]),
        "amount": [10.0, 20.0, 30.0],
        "ieee_num_card1": [100.0] * 3,
        "ieee_num_addr1": [200.0] * 3,
        "ieee_num_d1": [1.0, 1.0, 2.0],
        "customer_prior_amount_mean_24h": [0.0, 10.0, 15.0],
        "customer_prior_amount_mean_168h": [0.0, 10.0, 15.0],
        "terminal_prior_amount_mean_24h": [0.0, 10.0, 15.0],
    })
    result = add_point_in_time_features(frame)
    assert result["uid_prior_count"].tolist() == [0, 1, 2]
    assert np.isnan(result.loc[0, "uid_prior_amount_mean"])
    assert result.loc[2, "uid_prior_amount_mean"] == 15.0
    changed_future = frame.copy()
    changed_future.loc[2, "amount"] = 9999.0
    repeated = add_point_in_time_features(changed_future)
    pd.testing.assert_frame_equal(result.iloc[:2], repeated.iloc[:2])


def test_unknown_model_candidate_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported model candidate"):
        build_baseline_pipeline(candidate_name="unknown")


def test_native_hgb_keeps_missing_values_for_training() -> None:
    features, labels = _training_frame(rows=80)
    features.loc[labels == 1, "amount"] = np.nan
    model = build_baseline_pipeline(
        candidate_name="hist_gradient_boosting_native", max_iter=20
    )
    assert model.named_steps["classifier"].early_stopping is False
    model.fit(features, labels)
    transformed = model.named_steps["preprocess"].transform(features)
    assert np.isnan(transformed[:, 0]).sum() == int(labels.sum())
    assert np.isfinite(model.predict_proba(features)[:, 1]).all()


def test_split_manifest_does_not_publish_test_labels() -> None:
    frame = pd.DataFrame({
        "transaction_id": [str(index) for index in range(20)],
        "event_time": pd.date_range("2025-01-01", periods=20, tz="UTC"),
        "is_fraud": [index % 2 for index in range(20)],
    })
    manifest = _split_manifest(chronological_split(frame))
    assert "fraud_count" in manifest["validation"]
    assert "fraud_count" not in manifest["test"]
    assert "fraud_prevalence" not in manifest["test"]


def test_expanding_oof_keeps_dataframe_chunks() -> None:
    features, labels = _training_frame(rows=400)
    event_time = pd.date_range("2025-01-01", periods=len(features), freq="min", tz="UTC")
    features["transaction_id"] = [f"tx-{index}" for index in range(len(features))]
    features["customer_id"] = [f"customer-{index % 20}" for index in range(len(features))]
    features["event_time"] = event_time
    features["label_available_time"] = event_time
    features["is_fraud"] = labels
    model_config = {
        "random_state": 2026,
        "max_iter": 30,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0,
        "calibration_fraction": 0.15,
    }
    result = _expanding_oof_scores(
        features,
        model_config,
        "logistic_regression",
        DEFAULT_FEATURES,
        n_chunks=4,
    )
    assert len(result) == 300
    assert result["split"].eq("train_oof").all()
    assert result["upstream_score"].between(0, 1).all()


def test_feature_resolver_includes_ieee_decision_time_features() -> None:
    features, _ = _training_frame(rows=5)
    features["ieee_num_c1"] = [1.0, 2.0, np.nan, 3.0, 4.0]
    features["ieee_cat_m1"] = ["T", "F", None, "T", "F"]
    resolved = resolve_feature_columns(features)
    assert "ieee_num_c1" in resolved.numeric
    assert "ieee_cat_m1" in resolved.categorical


def test_feature_resolver_screens_numeric_features_using_training_labels() -> None:
    features, labels = _training_frame(rows=100)
    features["ieee_num_signal"] = labels.astype(float)
    features["ieee_num_noise_a"] = np.arange(100, dtype=float) % 3
    features["ieee_num_noise_b"] = np.arange(100, dtype=float) % 7
    resolved = resolve_feature_columns(
        features,
        labels=pd.Series(labels),
        max_source_numeric_features=1,
    )
    assert "ieee_num_signal" in resolved.numeric
    assert "ieee_num_noise_a" not in resolved.numeric


def test_feature_screening_can_select_missingness_signal() -> None:
    features, labels = _training_frame(rows=100)
    features["ieee_num_missing_signal"] = np.where(labels == 1, np.nan, 1.0)
    features["ieee_num_noise"] = np.arange(100, dtype=float) % 3
    resolved = resolve_feature_columns(
        features, labels=pd.Series(labels), max_source_numeric_features=1
    )
    assert "ieee_num_missing_signal" in resolved.numeric
