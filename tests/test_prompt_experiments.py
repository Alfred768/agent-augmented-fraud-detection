from __future__ import annotations

import pandas as pd

from fraud_detection.evaluation.prompt_experiments import (
    PromptPromotionGates,
    evaluate_prompt_variants,
    risk_level_transition,
    select_prompt_or_recommend_post_training,
)


def _population() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["blocked", "reviewed", "allowed"],
            "route_action": ["block", "review", "allow"],
            "is_fraud": [1, 1, 0],
            "amount": [100.0, 200.0, 50.0],
        }
    )


def _outputs(level: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["reviewed"],
            "ground_truth": [1],
            "amount": [200.0],
            "response": [f"RISK_LEVEL: {level}"],
            "latency_s": [0.1],
            "prompt_tokens": [100],
        }
    )


def test_prompt_gate_can_skip_quality_driven_post_training() -> None:
    report = evaluate_prompt_variants(
        _population(),
        {"current_only": _outputs(1), "full_context": _outputs(5)},
    )
    decision = select_prompt_or_recommend_post_training(
        report,
        PromptPromotionGates(
            minimum_primary_lift_over_upstream=0.1,
            minimum_f1_lift_over_upstream=0.0,
            maximum_legitimate_value_decline_rate=0.1,
        ),
    )

    assert decision["selected_prompt"] == "full_context"
    assert decision["prompt_only_satisfies_quality_gate"] is True
    assert decision["next_step"] == "freeze_prompt_and_skip_quality_driven_post_training"


def test_prompt_gate_recommends_post_training_only_after_a_valid_prompt_misses_quality() -> None:
    report = evaluate_prompt_variants(_population(), {"full_context": _outputs(1)})
    decision = select_prompt_or_recommend_post_training(
        report,
        PromptPromotionGates(
            minimum_primary_lift_over_upstream=0.1,
            minimum_f1_lift_over_upstream=0.0,
            maximum_legitimate_value_decline_rate=0.1,
        ),
    )

    assert decision["selected_prompt"] == "full_context"
    assert decision["prompt_only_satisfies_quality_gate"] is False
    assert (
        decision["next_step"]
        == "run_post_training_experiment_with_the_selected_prompt"
    )


def test_prompt_evaluation_rejects_a_different_cohort() -> None:
    outputs = _outputs(5)
    outputs.loc[0, "transaction_id"] = "different"
    try:
        evaluate_prompt_variants(_population(), {"bad": outputs})
    except ValueError as exc:
        assert "cohort mismatch" in str(exc)
    else:
        raise AssertionError("Expected a cohort mismatch")


def test_risk_level_transition_pairs_identical_transactions() -> None:
    transition = risk_level_transition(_outputs(1), _outputs(5))
    assert transition.loc[1, 5] == 1
