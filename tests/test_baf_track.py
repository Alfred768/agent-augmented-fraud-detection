from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection.baf.data import (
    BAF_CATEGORICAL_FEATURES,
    BAF_NUMERIC_FEATURES,
    canonicalize_baf,
)
from fraud_detection.baf.evaluation import evaluate_baf_reviewer
from fraud_detection.baf.features import (
    BAF_ENGINEERED_CATEGORICAL_FEATURES,
    BAF_ENGINEERED_FEATURE_COLUMNS,
    BAF_ENGINEERED_NUMERIC_FEATURES,
    engineer_baf_features,
)
from fraud_detection.baf.prompt import (
    BAF_MODEL_FEATURES,
    BafApplicationPromptBuilder,
    render_baf_review_prompts,
)
from fraud_detection.baf.rewards import baf_outcome_rewards
from fraud_detection.baf.routing import select_baf_uncertainty_router
from fraud_detection.baf.upstream import train_baf_upstream
from fraud_detection.cli import command_build_baf_prompts


def _raw_baf(rows: int = 16) -> pd.DataFrame:
    frame = pd.DataFrame(index=range(rows))
    frame["fraud_bool"] = [(index // 8) % 2 for index in range(rows)]
    frame["month"] = [index % 8 for index in range(rows)]
    for column in BAF_NUMERIC_FEATURES:
        frame[column] = np.arange(rows, dtype=float) + 0.25
    frame.loc[0, "prev_address_months_count"] = -1
    frame.loc[0, "intended_balcon_amount"] = -1
    frame.loc[0, "device_distinct_emails_8w"] = -1
    categorical_defaults = {
        "payment_type": "AA",
        "employment_status": "CA",
        "email_is_free": 1,
        "housing_status": "BA",
        "phone_home_valid": 0,
        "phone_mobile_valid": 1,
        "has_other_cards": 0,
        "foreign_request": 1,
        "source": "INTERNET",
        "device_os": "windows",
        "keep_alive_session": 0,
    }
    for column in BAF_CATEGORICAL_FEATURES:
        frame[column] = categorical_defaults[column]
    frame["device_fraud_count"] = 0
    return frame


def test_baf_canonicalization_drops_target_metadata_from_features() -> None:
    canonical = canonicalize_baf(_raw_baf())
    assert canonical["application_id"].is_unique
    assert set(canonical["application_month"]) == set(range(8))
    assert "device_fraud_count" not in canonical
    assert "month" not in canonical
    assert "fraud_bool" not in canonical
    assert set(BAF_MODEL_FEATURES) <= set(canonical)


def test_baf_feature_engineering_is_row_local_and_missing_aware() -> None:
    canonical = canonicalize_baf(_raw_baf())
    engineered = engineer_baf_features(canonical)
    assert set(BAF_ENGINEERED_NUMERIC_FEATURES) <= set(engineered)
    assert set(BAF_ENGINEERED_CATEGORICAL_FEATURES) <= set(engineered)
    assert set(BAF_ENGINEERED_FEATURE_COLUMNS.all) <= set(engineered)
    first = engineered.loc[engineered["application_id"].eq("baf_base_0")].iloc[0]
    assert first["missing_feature_count"] == 3
    assert first["previous_address_missing"] == 1
    assert first["intended_balance_missing"] == 1
    assert first["device_emails_missing"] == 1
    assert first["application_month_index"] == first["application_month"]

    relabeled = canonical.copy()
    relabeled["is_fraud"] = 1 - relabeled["is_fraud"]
    relabeled_features = engineer_baf_features(relabeled)
    pd.testing.assert_frame_equal(
        engineered[BAF_ENGINEERED_FEATURE_COLUMNS.all],
        relabeled_features[BAF_ENGINEERED_FEATURE_COLUMNS.all],
    )


def test_fixed_baf_prompt_has_stable_schema_and_explicit_missing_values() -> None:
    canonical = canonicalize_baf(_raw_baf())
    application = canonical.loc[canonical["application_id"].eq("baf_base_0")].iloc[0]
    builder = BafApplicationPromptBuilder()
    first = builder.build(application, upstream_score=0.17)
    second = builder.build(canonical.iloc[1], upstream_score=0.42)

    assert first.template_sha256 == second.template_sha256
    assert first.schema_sha256 == second.schema_sha256
    assert first.payload.keys() == second.payload.keys()
    assert first.payload["address_and_bank_tenure"]["previous_address_months"] == "MISSING"
    assert first.payload["financial_request"]["intended_balance_amount"] == "MISSING"
    assert first.payload["device_and_session"]["distinct_emails_on_device_8w"] == "MISSING"
    visible = json.dumps(first.messages)
    assert "fraud_bool" not in visible
    assert '"month"' not in visible
    assert "device_fraud_count" not in visible
    assert first.approximate_tokens < 2048


def test_baf_router_reviews_low_margin_cases_and_respects_review_budget() -> None:
    labels = np.array([0] * 100 + [1] * 20)
    scores = pd.Series(
        np.concatenate([np.linspace(0.001, 0.20, 100), np.linspace(0.08, 0.95, 20)]),
        index=np.arange(10_000, 10_120),
    )
    router = select_baf_uncertainty_router(
        labels,
        scores,
        target_review_rate=0.10,
        maximum_legitimate_decline_rate=0.01,
    )
    actions = router.apply(scores)
    assert actions.index.equals(scores.index)
    assert 0.08 <= actions.eq("review").mean() <= 0.12
    assert actions.eq("block").any()
    assert actions.loc[scores.ge(router.decision_threshold)].eq("block").all()
    assert actions.loc[scores.lt(router.decision_threshold)].ne("block").all()
    assert actions.isin({"allow", "review", "block"}).all()


def test_baf_upstream_creates_temporal_oof_validation_and_test_predictions() -> None:
    pytest.importorskip("lightgbm")
    canonical = canonicalize_baf(_raw_baf(160))
    result = train_baf_upstream(
        canonical,
        model_config={
            "n_jobs": 1,
            "random_state": 2026,
            "candidates": [
                {
                    "name": "small_unweighted",
                    "feature_set": "engineered",
                    "class_weight": None,
                    "max_iter": 5,
                },
                {
                    "name": "small_balanced",
                    "feature_set": "raw",
                    "class_weight": "balanced",
                    "max_iter": 5,
                },
            ],
        },
        router_config={
            "target_review_rate": 0.10,
            "maximum_legitimate_decline_rate": 0.10,
        },
    )
    assert set(result.predictions["split"]) == {"train_oof", "validation", "test"}
    assert result.predictions["route_action"].notna().all()
    assert len(result.report["candidate_selection"]) == 2
    assert result.report["selected_upstream_config"]["name"] in {
        "small_unweighted",
        "small_balanced",
    }
    frontier = result.report["validation_routing_frontier"]
    assert len(frontier) == 10
    assert {row["target_review_rate"] for row in frontier} == {0.10, 0.15, 0.20, 0.25, 0.30}
    assert all(
        row["best_case_composite_fnr"]
        <= row["composite_fnr_at_reviewer_recall_90pct"]
        <= row["composite_fnr_at_reviewer_recall_80pct"]
        for row in frontier
    )
    assert sum(
        item["gain_share"] for item in result.report["selected_feature_importance"]
    ) == pytest.approx(1.0)
    assert all(
        {"oof", "validation", "selection_eligible"} <= set(candidate)
        for candidate in result.report["candidate_selection"]
    )
    assert result.report["validation_routing"]["fraud_block_or_review_coverage"] + result.report[
        "validation_routing"
    ]["fraud_allow_rate"] == pytest.approx(1.0)
    assert set(
        result.predictions.loc[result.predictions["split"].eq("train_oof"), "application_month"]
    ) == {2, 3, 4, 5}
    assert set(
        result.predictions.loc[result.predictions["split"].eq("validation"), "application_month"]
    ) == {6}
    assert set(
        result.predictions.loc[result.predictions["split"].eq("test"), "application_month"]
    ) == {7}


def test_baf_prompt_renderer_and_policy_use_identical_review_ids() -> None:
    canonical = canonicalize_baf(_raw_baf())
    predictions = canonical[["application_id", "application_month"]].copy()
    predictions["upstream_score"] = np.linspace(0.01, 0.99, len(predictions))
    predictions["split"] = np.where(predictions["application_month"].eq(7), "test", "validation")
    predictions["route_action"] = np.where(predictions.index % 2 == 0, "review", "allow")
    predictions["upstream_only_block"] = predictions["upstream_score"].ge(0.8)
    records = render_baf_review_prompts(
        canonical,
        predictions,
        splits=["validation"],
    )
    expected = set(
        predictions.loc[
            predictions["split"].eq("validation") & predictions["route_action"].eq("review"),
            "application_id",
        ]
    )
    assert {record["application_id"] for record in records} == expected

    outputs = pd.DataFrame(
        {
            "application_id": [record["application_id"] for record in records],
            "response": [
                "RISK_LEVEL: 5" if record["ground_truth"] else "RISK_LEVEL: 1" for record in records
            ],
        }
    )
    population = predictions.loc[predictions["split"].eq("validation")].merge(
        canonical[["application_id", "is_fraud"]],
        on="application_id",
        validate="one_to_one",
    )
    report = evaluate_baf_reviewer(population, outputs)
    assert report["reviewer"]["parse_success_rate"] == 1.0
    assert report["combined_policy"]["recall"] >= report["upstream_only"]["recall"]


def test_baf_training_prompts_are_balanced_before_rendering(tmp_path) -> None:
    canonical = canonicalize_baf(_raw_baf(24))
    canonical["is_fraud"] = [0] * 18 + [1] * 6
    predictions = canonical[["application_id", "application_month"]].copy()
    predictions["upstream_score"] = np.linspace(0.01, 0.99, len(predictions))
    predictions["split"] = "train_oof"
    predictions["route_action"] = "review"

    data_path = tmp_path / "baf.parquet"
    predictions_path = tmp_path / "predictions.parquet"
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "prompts.jsonl"
    canonical.to_parquet(data_path, index=False)
    predictions.to_parquet(predictions_path, index=False)
    config_path.write_text(
        "prompt:\n  version: baf-test-v1\n  target_input_tokens: 2048\n",
        encoding="utf-8",
    )
    command_build_baf_prompts(
        argparse.Namespace(
            config=str(config_path),
            data=str(data_path),
            predictions=str(predictions_path),
            output=str(output_path),
            splits=["train_oof"],
            balance_ground_truth=True,
        )
    )

    records = [json.loads(line) for line in output_path.read_text().splitlines()]
    labels = pd.Series([record["ground_truth"] for record in records])
    assert len(records) == 12
    assert labels.value_counts().to_dict() == {0: 6, 1: 6}


def test_baf_grpo_reward_matches_level_five_policy_and_asymmetric_cost() -> None:
    rewards = baf_outcome_rewards(
        [
            "RISK_LEVEL: 5",
            [{"role": "assistant", "content": "RISK_LEVEL: 1"}],
            "RISK_LEVEL: 5",
            "RISK_LEVEL: 4",
            "The risk level is 5",
        ],
        [1, 0, 0, 1, 1],
    )
    assert rewards == [1.0, 1.0, -4.0, -1.0, -5.0]
