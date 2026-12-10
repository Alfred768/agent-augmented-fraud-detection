from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection.baf.data import (
    BAF_MODEL_FEATURES,
    validate_baf,
)
from fraud_detection.baf.features import (
    BAF_ENGINEERED_CATEGORICAL_FEATURES,
    BAF_ENGINEERED_FEATURE_COLUMNS,
    BAF_ENGINEERED_NUMERIC_FEATURES,
    BAF_RAW_FEATURE_COLUMNS,
    engineer_baf_features,
)
from fraud_detection.baf.routing import (
    BafUncertaintyRouter,
    baf_routing_report,
    select_baf_uncertainty_router,
)
from fraud_detection.models.traditional import (
    CalibratedFraudModel,
    build_baseline_pipeline,
    fit_platt_calibrator,
    predict_fraud_probability,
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

    Months 2--5 receive forward-chaining OOF scores. Candidate models are fitted on
    months 0--4, calibrated on month 5, selected and routed on month 6, and evaluated
    on month 7.
    """
    candidates = _candidate_configs(model_config)
    validated = validate_baf(applications)
    frame = (
        engineer_baf_features(validated)
        if any(
            str(candidate.get("feature_set", "engineered")) == "engineered"
            for candidate in candidates
        )
        else validated
    )
    fit = frame.loc[frame["application_month"] <= 4]
    calibration = frame.loc[frame["application_month"] == 5]
    validation = frame.loc[frame["application_month"] == 6]
    test = frame.loc[frame["application_month"] == 7]
    if any(part.empty for part in (fit, calibration, validation, test)):
        raise ValueError("BAF requires non-empty months 0--7")
    router_kwargs = {
        "target_review_rate": float(router_config.get("target_review_rate", 0.10)),
        "maximum_legitimate_decline_rate": float(
            router_config.get("maximum_legitimate_decline_rate", 0.005)
        ),
    }
    coverage_tolerance = float(model_config.get("selection_coverage_tolerance", 0.0025))
    if not 0 <= coverage_tolerance < 1:
        raise ValueError("selection_coverage_tolerance must be within [0, 1)")
    candidate_reports: list[dict[str, Any]] = []
    candidate_artifacts: list[
        tuple[
            int,
            dict[str, Any],
            pd.DataFrame,
            BafUncertaintyRouter,
            CalibratedFraudModel,
            pd.DataFrame,
            BafUncertaintyRouter,
        ]
    ] = []
    for candidate_index, candidate_config in enumerate(candidates):
        print(
            f"Training BAF upstream candidate {candidate_index + 1}/{len(candidates)}: "
            f"{candidate_config['name']}",
            flush=True,
        )
        oof_candidate = _forward_oof_predictions(frame, candidate_config)
        candidate_router = select_baf_uncertainty_router(
            oof_candidate["is_fraud"],
            oof_candidate["upstream_score"],
            **router_kwargs,
        )
        oof_report = _candidate_report(oof_candidate, candidate_router)
        candidate_model = _fit_calibrated(fit, calibration, candidate_config)
        candidate_validation = _prediction_frame(
            validation,
            predict_fraud_probability(candidate_model, validation),
            "validation",
        )
        candidate_evaluation_router = select_baf_uncertainty_router(
            candidate_validation["is_fraud"],
            candidate_validation["upstream_score"],
            **router_kwargs,
        )
        validation_report = _candidate_report(
            candidate_validation,
            candidate_evaluation_router,
        )
        candidate_reports.append(
            {
                "name": candidate_config["name"],
                "config": candidate_config,
                "oof": oof_report,
                "validation": validation_report,
            }
        )
        candidate_artifacts.append(
            (
                candidate_index,
                candidate_config,
                oof_candidate,
                candidate_router,
                candidate_model,
                candidate_validation,
                candidate_evaluation_router,
            )
        )

    if not candidate_artifacts:
        raise ValueError("BAF upstream search produced no candidate models")
    best_coverage = max(
        report["validation"]["fraud_block_or_review_coverage"] for report in candidate_reports
    )
    eligible_names = {
        report["name"]
        for report in candidate_reports
        if report["validation"]["fraud_block_or_review_coverage"]
        >= best_coverage - coverage_tolerance
    }
    for report in candidate_reports:
        report["selection_eligible"] = report["name"] in eligible_names
    reports_by_name = {report["name"]: report for report in candidate_reports}
    selected = max(
        (artifact for artifact in candidate_artifacts if artifact[1]["name"] in eligible_names),
        key=lambda artifact: (
            reports_by_name[artifact[1]["name"]]["validation"]["average_precision"],
            reports_by_name[artifact[1]["name"]]["oof"]["worst_month_fraud_coverage"],
            reports_by_name[artifact[1]["name"]]["validation"]["roc_auc"],
            reports_by_name[artifact[1]["name"]]["oof"]["fraud_block_or_review_coverage"],
            -artifact[0],
        ),
    )
    (
        _,
        selected_config,
        oof_predictions,
        train_router,
        final_model,
        validation_predictions,
        evaluation_router,
    ) = selected
    candidate_artifacts.clear()
    print(f"Selected BAF upstream candidate: {selected_config['name']}", flush=True)
    test_predictions = _prediction_frame(
        test,
        predict_fraud_probability(final_model, test),
        "test",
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
        "raw_feature_columns": list(BAF_MODEL_FEATURES),
        "engineered_feature_columns": [
            *BAF_ENGINEERED_NUMERIC_FEATURES,
            *BAF_ENGINEERED_CATEGORICAL_FEATURES,
        ],
        "selected_feature_columns": final_model.features.all,
        "selected_feature_missing_rates": {
            column: float(frame[column].isna().mean())
            for column in final_model.features.numeric
            if frame[column].isna().any()
        },
        "selected_feature_importance": _lightgbm_feature_importance(final_model),
        "fit_months": [0, 1, 2, 3, 4],
        "calibration_month": 5,
        "validation_month": 6,
        "test_month": 7,
        "selection_protocol": "validation_month_6_with_forward_oof_stability",
        "selection_coverage_tolerance": coverage_tolerance,
        "selection_objective": [
            "validation_fraud_coverage_equivalence_band",
            "validation_average_precision",
            "oof_worst_month_fraud_coverage",
            "validation_roc_auc",
            "oof_fraud_block_or_review_coverage",
        ],
        "selected_upstream_config": selected_config,
        "candidate_selection": candidate_reports,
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
        "validation_routing_frontier": _routing_frontier(
            validation_predictions,
            review_rates=router_config.get(
                "diagnostic_review_rates",
                [0.10, 0.15, 0.20, 0.25, 0.30],
            ),
            budgets=router_config.get(
                "diagnostic_legitimate_decline_budgets",
                [0.005, 0.01],
            ),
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


def _candidate_configs(model_config: dict[str, Any]) -> list[dict[str, Any]]:
    control_keys = {"candidates", "selection_coverage_tolerance"}
    shared = {key: value for key, value in model_config.items() if key not in control_keys}
    declared = model_config.get("candidates")
    if declared is None:
        return [{"name": "configured_lightgbm", **shared}]
    if not isinstance(declared, list) or not declared:
        raise ValueError("upstream.candidates must be a non-empty list")
    candidates: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, values in enumerate(declared):
        if not isinstance(values, dict):
            raise TypeError("Each BAF upstream candidate must be a mapping")
        name = str(values.get("name", f"candidate_{index}"))
        if name in names:
            raise ValueError(f"Duplicate BAF upstream candidate name: {name}")
        names.add(name)
        candidates.append({**shared, **values, "name": name})
    return candidates


def _forward_oof_predictions(
    frame: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for target_month in range(2, 6):
        fit = frame.loc[frame["application_month"] < target_month - 1]
        calibration = frame.loc[frame["application_month"] == target_month - 1]
        target = frame.loc[frame["application_month"] == target_month]
        if fit.empty or calibration.empty or target.empty:
            raise ValueError(f"BAF month {target_month} cannot form a forward OOF fold")
        fold_model = _fit_calibrated(fit, calibration, config)
        parts.append(
            _prediction_frame(target, predict_fraud_probability(fold_model, target), "train_oof")
        )
    return pd.concat(parts, ignore_index=True)


def _candidate_report(
    predictions: pd.DataFrame,
    router: BafUncertaintyRouter,
) -> dict[str, Any]:
    labels = predictions["is_fraud"].astype(int)
    actions = router.apply(predictions["upstream_score"])
    fraud = labels.eq(1)
    monthly_coverage: dict[str, float] = {}
    for month in sorted(predictions["application_month"].unique()):
        month_fraud = predictions["application_month"].eq(month) & fraud
        if month_fraud.any():
            monthly_coverage[str(int(month))] = float(
                actions.loc[month_fraud].isin({"block", "review"}).mean()
            )
    routing = baf_routing_report(labels, predictions["upstream_score"], router)
    return {
        "roc_auc": float(roc_auc_score(labels, predictions["upstream_score"])),
        "average_precision": float(average_precision_score(labels, predictions["upstream_score"])),
        "fraud_block_or_review_coverage": float(
            actions.loc[fraud].isin({"block", "review"}).mean()
        ),
        "fraud_allow_rate": float(actions.loc[fraud].eq("allow").mean()),
        "worst_month_fraud_coverage": min(monthly_coverage.values()),
        "monthly_fraud_coverage": monthly_coverage,
        "routing": routing,
    }


def _routing_frontier(
    predictions: pd.DataFrame,
    *,
    review_rates: Any,
    budgets: Any,
) -> list[dict[str, Any]]:
    if not isinstance(review_rates, list) or not review_rates:
        raise ValueError("diagnostic_review_rates must be a non-empty list")
    if not isinstance(budgets, list) or not budgets:
        raise ValueError("diagnostic_legitimate_decline_budgets must be a non-empty list")
    frontier: list[dict[str, Any]] = []
    for raw_budget in budgets:
        for raw_review_rate in review_rates:
            budget = float(raw_budget)
            review_rate = float(raw_review_rate)
            router = select_baf_uncertainty_router(
                predictions["is_fraud"],
                predictions["upstream_score"],
                target_review_rate=review_rate,
                maximum_legitimate_decline_rate=budget,
            )
            routing = baf_routing_report(
                predictions["is_fraud"],
                predictions["upstream_score"],
                router,
            )
            frontier.append(
                {
                    "target_review_rate": review_rate,
                    "maximum_legitimate_decline_rate": budget,
                    **routing,
                    "composite_fnr_at_reviewer_recall_80pct": (
                        routing["fraud_allow_rate"] + routing["fraud_review_coverage"] * 0.20
                    ),
                    "composite_fnr_at_reviewer_recall_90pct": (
                        routing["fraud_allow_rate"] + routing["fraud_review_coverage"] * 0.10
                    ),
                    "best_case_composite_fnr": routing["fraud_allow_rate"],
                }
            )
    return frontier


def _lightgbm_feature_importance(model: CalibratedFraudModel) -> list[dict[str, Any]]:
    classifier = model.estimator.named_steps["classifier"]
    gains = np.asarray(classifier.booster_.feature_importance(importance_type="gain"), dtype=float)
    if len(gains) != len(model.features.all):
        raise RuntimeError(
            "LightGBM feature importance does not match the selected feature contract"
        )
    total = float(gains.sum())
    normalized = gains / total if total > 0 else np.zeros_like(gains)
    engineered = set(BAF_ENGINEERED_NUMERIC_FEATURES) | set(BAF_ENGINEERED_CATEGORICAL_FEATURES)
    records = [
        {
            "feature": name,
            "kind": "engineered" if name in engineered else "raw",
            "gain_share": float(share),
        }
        for name, share in zip(model.features.all, normalized, strict=True)
    ]
    return sorted(records, key=lambda record: (-record["gain_share"], record["feature"]))


def _fit_calibrated(
    fit: pd.DataFrame,
    calibration: pd.DataFrame,
    config: dict[str, Any],
) -> CalibratedFraudModel:
    if fit["is_fraud"].nunique() != 2 or calibration["is_fraud"].nunique() != 2:
        raise ValueError("BAF fit and calibration windows must contain both classes")
    class_weight = config.get("class_weight", "balanced")
    if class_weight in {"none", "null"}:
        class_weight = None
    feature_set = str(config.get("feature_set", "engineered"))
    if feature_set == "raw":
        features = BAF_RAW_FEATURE_COLUMNS
    elif feature_set == "engineered":
        features = BAF_ENGINEERED_FEATURE_COLUMNS
    else:
        raise ValueError("BAF feature_set must be 'raw' or 'engineered'")
    model = build_baseline_pipeline(
        candidate_name="lightgbm",
        random_state=int(config.get("random_state", 2026)),
        max_iter=int(config.get("max_iter", 300)),
        learning_rate=float(config.get("learning_rate", 0.03)),
        max_leaf_nodes=int(config.get("max_leaf_nodes", 31)),
        l2_regularization=float(config.get("l2_regularization", 1.0)),
        lightgbm_n_jobs=int(config.get("n_jobs", -1)),
        lightgbm_class_weight=class_weight,
        lightgbm_min_child_samples=int(config.get("min_child_samples", 50)),
        lightgbm_max_bin=int(config.get("max_bin", 127)),
        lightgbm_colsample_bytree=float(config.get("colsample_bytree", 0.8)),
        lightgbm_subsample=float(config.get("subsample", 1.0)),
        lightgbm_subsample_freq=int(config.get("subsample_freq", 0)),
        lightgbm_reg_alpha=float(config.get("reg_alpha", 0.0)),
        features=features,
    )
    categorical_indices = list(range(len(features.numeric), len(features.all)))
    model.fit(
        fit[features.all],
        fit["is_fraud"],
        classifier__categorical_feature=categorical_indices,
    )
    return fit_platt_calibrator(model, calibration, features=features)


def _prediction_frame(
    frame: pd.DataFrame,
    scores: np.ndarray,
    split: str,
) -> pd.DataFrame:
    result = frame[["application_id", "application_month", "is_fraud"]].copy()
    result["upstream_score"] = np.asarray(scores, dtype=float)
    result["split"] = split
    return result
