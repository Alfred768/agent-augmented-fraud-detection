import numpy as np
import pandas as pd
import pytest

from fraud_detection.routing.policy import (
    RouteAction,
    quantile_threshold_candidates,
    select_router_policy,
)


def test_router_selection_obeys_review_and_block_constraints() -> None:
    validation = pd.DataFrame(
        {
            "upstream_score": [0.95, 0.75, 0.20, 0.01],
            "is_fraud": [1, 0, 1, 0],
            "amount": [100.0, 1_000.0, 50.0, 100.0],
            "customer_prior_count_1h": [0, 0, 0, 0],
        }
    )
    selected = select_router_policy(
        validation,
        block_threshold_candidates=[0.9],
        review_lower_candidates=[0.1, 0.7],
        max_review_rate=0.25,
        max_legitimate_value_block_rate=0.01,
        minimum_fraud_count_coverage=0.5,
        minimum_block_precision=0.8,
        burst_count_1h=4,
        high_amount=10_000,
    )
    actions = selected.policy.apply(validation)
    assert actions.eq(RouteAction.REVIEW.value).mean() <= 0.25
    assert actions.iloc[0] == RouteAction.BLOCK.value
    assert selected.block_precision == 1.0
    assert selected.fraud_count_covered_by_block_or_review == 0.5


def test_quantile_thresholds_follow_observed_score_scale() -> None:
    scores = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    thresholds = quantile_threshold_candidates(scores, [0.5, 0.9, 1.0])
    assert thresholds[:2] == pytest.approx([0.03, 0.046])
    assert thresholds[2] > scores.max()


def test_no_block_policy_does_not_claim_perfect_block_precision() -> None:
    validation = pd.DataFrame(
        {
            "upstream_score": [0.9, 0.8, 0.2, 0.1],
            "is_fraud": [1, 0, 1, 0],
            "amount": [100.0, 100.0, 100.0, 100.0],
        }
    )
    selected = select_router_policy(
        validation,
        block_threshold_candidates=[1.0],
        review_lower_candidates=[0.15],
        max_review_rate=0.75,
        max_legitimate_value_block_rate=0.0,
        minimum_fraud_count_coverage=1.0,
        minimum_block_precision=0.8,
        burst_count_1h=4,
        high_amount=10_000,
    )
    assert selected.upstream_block_rate == 0.0
    assert selected.block_precision is None


def test_router_selection_reports_closest_failed_candidate() -> None:
    validation = pd.DataFrame(
        {
            "upstream_score": [0.9, 0.8, 0.2, 0.1],
            "is_fraud": [0, 0, 1, 1],
            "amount": [100.0, 100.0, 100.0, 100.0],
        }
    )
    with pytest.raises(ValueError, match="Closest candidate.*fraud_count_coverage"):
        select_router_policy(
            validation,
            block_threshold_candidates=[0.85],
            review_lower_candidates=[0.75],
            max_review_rate=0.25,
            max_legitimate_value_block_rate=0.0,
            minimum_fraud_count_coverage=0.5,
            minimum_block_precision=1.0,
            burst_count_1h=4,
            high_amount=10_000,
        )


def test_router_selection_enforces_review_cap_in_each_period() -> None:
    validation = pd.DataFrame({
        "upstream_score": [0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        "is_fraud": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        "amount": [10.0] * 10,
    })
    periods = pd.Series(["early"] * 5 + ["late"] * 5)
    selected = select_router_policy(
        validation,
        block_threshold_candidates=[1.0],
        review_lower_candidates=[0.85, 0.95],
        max_review_rate=0.20,
        review_periods=periods,
        max_legitimate_value_block_rate=0.0,
        minimum_fraud_count_coverage=0.0,
        minimum_block_precision=0.8,
        burst_count_1h=4,
        high_amount=10_000,
    )
    reviewed = selected.policy.apply(validation).eq("review")
    assert reviewed.mean() <= 0.20
    assert reviewed.groupby(periods).mean().max() <= 0.20

