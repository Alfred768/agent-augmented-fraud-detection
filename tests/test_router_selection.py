import pandas as pd

from fraud_detection.routing.policy import RouteAction, select_router_policy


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
        burst_count_1h=4,
        high_amount=10_000,
    )
    actions = selected.policy.apply(validation)
    assert actions.eq(RouteAction.REVIEW.value).mean() <= 0.25
    assert actions.iloc[0] == RouteAction.BLOCK.value

