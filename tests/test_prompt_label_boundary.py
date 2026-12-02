from __future__ import annotations

import pandas as pd

from fraud_detection.prompts.render import render_review_prompts
from fraud_detection.serving.prompt import PromptPackage


class _Builder:
    def build(self, request: object) -> PromptPackage:
        return PromptPackage(
            messages=[{"role": "user", "content": "review transaction"}],
            approximate_tokens=2,
            history_events=0,
            prompt_version="test-v1",
            components={},
        )


def test_test_review_prompt_has_no_outcome_metadata() -> None:
    transactions = pd.DataFrame({
        "transaction_id": ["validation-1", "test-1"],
        "event_time": pd.date_range("2025-01-01", periods=2, tz="UTC"),
        "customer_id": ["a", "b"],
        "terminal_id": ["x", "y"],
        "amount": [10.0, 20.0],
        "country": ["AA", "BB"],
        "is_fraud": [1, 1],
    })
    predictions = pd.DataFrame({
        "transaction_id": ["validation-1", "test-1"],
        "upstream_score": [0.8, 0.8],
        "route_action": ["review", "review"],
        "split": ["validation", "test"],
    })
    records = render_review_prompts(
        transactions, predictions, prompt_builder=_Builder()
    )
    assert records[0]["ground_truth"] == 1
    assert "ground_truth" not in records[1]
