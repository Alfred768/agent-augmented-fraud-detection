from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.baf.data import (
    BAF_CATEGORICAL_FEATURES,
    BAF_MODEL_FEATURES,
    BAF_NUMERIC_FEATURES,
    validate_baf,
)
from fraud_detection.baf.routing import (
    BafUncertaintyRouter,
    baf_routing_report,
    select_baf_uncertainty_router,
)
from fraud_detection.models.traditional import (
    CalibratedFraudModel,
    FeatureColumns,
    build_baseline_pipeline,
    fit_platt_calibrator,
    predict_fraud_probability,
)

BAF_FEATURE_COLUMNS = FeatureColumns(
    numeric=BAF_NUMERIC_FEATURES,
    categorical=BAF_CATEGORICAL_FEATURES,
)


@dataclass(frozen=True)
class BafUpstreamResult:
    model: CalibratedFraudModel
    predictions: pd.DataFrame
    train_router: BafUncertaintyRouter
    evaluation_router: BafUncertaintyRouter
    report: dict[str, Any]


def train_baf_upstream(
    applications: pd.DataFrame,
    *,
    model_config: dict[str, Any],
    router_config: dict[str, Any],
) -> BafUpstreamResult:
    """Fit a temporally honest LightGBM and create routed OOF/validation/test scores.

    Months 2--5 receive forward-chaining OOF scores. The final model is fitted on months
    0--4, calibrated on month 5, selected on month 6, and evaluated on month 7.
    """
    frame = validate_baf(applications)
    oof_parts: list[pd.DataFrame] = []
    for target_month in range(2, 6):
        fit = frame.loc[frame["application_month"] < target_month - 1]
        calibration = frame.loc[frame["application_month"] == target_month - 1]
        target = frame.loc[frame["application_month"] == target_month]
        if fit.empty or calibration.empty or target.empty:
            raise ValueError(f"BAF month {target_month} cannot form a forward OOF fold")
        fold_model = _fit_calibrated(fit, calibration, model_config)
        oof_parts.append(
            _prediction_frame(target, predict_fraud_probability(fold_model, target), "train_oof")
        )

    fit = frame.loc[frame["application_month"] <= 4]
    calibration = frame.loc[frame["application_month"] == 5]
    validation = frame.loc[frame["application_month"] == 6]
    test = frame.loc[frame["application_month"] == 7]
    if any(part.empty for part in (fit, calibration, validation, test)):
        raise ValueError("BAF requires non-empty months 0--7")
    final_model = _fit_calibrated(fit, calibration, model_config)
    validation_predictions = _prediction_frame(
        validation,
        predict_fraud_probability(final_model, validation),
        "validation",
    )
    test_predictions = _prediction_frame(
        test,
        predict_fraud_probability(final_model, test),
        "test",
    )
    oof_predictions = pd.concat(oof_parts, ignore_index=True)

    router_kwargs = {
        "target_review_rate": float(router_config.get("target_review_rate", 0.10)),
        "maximum_legitimate_decline_rate": float(
            router_config.get("maximum_legitimate_decline_rate", 0.01)
        ),
    }
    train_router = select_baf_uncertainty_router(
        oof_predictions["is_fraud"], oof_predictions["upstream_score"], **router_kwargs
    )
    evaluation_router = select_baf_uncertainty_router(
        validation_predictions["is_fraud"],
        validation_predictions["upstream_score"],
        **router_kwargs,
    )
    oof_predictions["route_action"] = train_router.apply(oof_predictions["upstream_score"])
    validation_predictions["route_action"] = evaluation_router.apply(
        validation_predictions["upstream_score"]
    )
    test_predictions["route_action"] = evaluation_router.apply(test_predictions["upstream_score"])
    predictions = pd.concat(
        [oof_predictions, validation_predictions, test_predictions], ignore_index=True
    )
    if predictions["route_action"].isna().any():
        raise RuntimeError("BAF router produced missing actions; score/index alignment is invalid")
    predictions["upstream_only_block"] = predictions["upstream_score"].ge(
        predictions["split"].map(
            {
                "train_oof": train_router.decision_threshold,
                "validation": evaluation_router.decision_threshold,
                "test": evaluation_router.decision_threshold,
            }
        )
    )
    report = {
        "feature_columns": list(BAF_MODEL_FEATURES),
        "fit_months": [0, 1, 2, 3, 4],
        "calibration_month": 5,
        "validation_month": 6,
        "test_month": 7,
        "train_router": train_router.to_dict(),
        "evaluation_router": evaluation_router.to_dict(),
        "training_oof_routing": baf_routing_report(
            oof_predictions["is_fraud"], oof_predictions["upstream_score"], train_router
        ),
        "validation_routing": baf_routing_report(
            validation_predictions["is_fraud"],
            validation_predictions["upstream_score"],
            evaluation_router,
        ),
        "test_routing_without_labels": {
            "route_counts": test_predictions["route_action"].value_counts().to_dict(),
            "review_rate": float(test_predictions["route_action"].eq("review").mean()),
        },
    }
    return BafUpstreamResult(
        model=final_model,
        predictions=predictions,
        train_router=train_router,
        evaluation_router=evaluation_router,
        report=report,
    )


def _fit_calibrated(
    fit: pd.DataFrame,
    calibration: pd.DataFrame,
    config: dict[str, Any],
) -> CalibratedFraudModel:
    if fit["is_fraud"].nunique() != 2 or calibration["is_fraud"].nunique() != 2:
        raise ValueError("BAF fit and calibration windows must contain both classes")
    model = build_baseline_pipeline(
        candidate_name="lightgbm",
        random_state=int(config.get("random_state", 2026)),
        max_iter=int(config.get("max_iter", 300)),
        learning_rate=float(config.get("learning_rate", 0.03)),
        max_leaf_nodes=int(config.get("max_leaf_nodes", 31)),
        l2_regularization=float(config.get("l2_regularization", 1.0)),
        lightgbm_n_jobs=int(config.get("n_jobs", -1)),
        features=BAF_FEATURE_COLUMNS,
    )
    categorical_indices = list(range(len(BAF_NUMERIC_FEATURES), len(BAF_MODEL_FEATURES)))
    model.fit(
        fit[list(BAF_MODEL_FEATURES)],
        fit["is_fraud"],
        classifier__categorical_feature=categorical_indices,
    )
    return fit_platt_calibrator(model, calibration, features=BAF_FEATURE_COLUMNS)


def _prediction_frame(
    frame: pd.DataFrame,
    scores: np.ndarray,
    split: str,
) -> pd.DataFrame:
    result = frame[["application_id", "application_month", "is_fraud"]].copy()
    result["upstream_score"] = np.asarray(scores, dtype=float)
    result["split"] = split
    return result
