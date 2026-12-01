import pandas as pd

from fraud_detection.evaluation.llm import parse_risk_level
from fraud_detection.evaluation.pipeline import combine_policy_decisions, evaluate_policy


def test_parser_is_strict() -> None:
    assert parse_risk_level("RISK_LEVEL: 4") == 4
    assert parse_risk_level("RISK_LEVEL: 0") is None
    assert parse_risk_level("RISK_LEVEL: 4 because velocity is high") is None
    assert parse_risk_level("```\nRISK_LEVEL: 4\n```") is None


def test_upstream_block_cannot_be_reversed() -> None:
    population = pd.DataFrame(
        {
            "transaction_id": ["blocked", "reviewed", "allowed"],
            "route_action": ["block", "review", "allow"],
            "is_fraud": [1, 1, 0],
            "amount": [100.0, 50.0, 20.0],
        }
    )
    review = pd.DataFrame({"transaction_id": ["reviewed"], "llm_block": [True]})
    result = combine_policy_decisions(population, review)
    assert result["final_block"].tolist() == [True, True, False]
    metrics = evaluate_policy(result)
    assert metrics["recall"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
