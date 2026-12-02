from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pandas as pd

from fraud_detection.cli import command_build_prompts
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


def test_prompt_builder_excludes_training_labels_unavailable_at_validation(tmp_path: Path) -> None:
    events = pd.to_datetime([
        "2025-01-01T00:00:00Z", "2025-01-05T00:00:00Z",
        "2025-01-10T00:00:00Z", "2025-01-20T00:00:00Z",
    ])
    data = pd.DataFrame({
        "transaction_id": ["mature", "immature", "validation", "test"],
        "event_time": events,
        "customer_id": ["a"] * 4,
        "terminal_id": ["x"] * 4,
        "amount": [10.0] * 4,
        "is_fraud": [0, 1, 0, 1],
        "label_available_time": pd.to_datetime([
            "2025-01-02T00:00:00Z", "2025-02-04T00:00:00Z",
            "2025-02-10T00:00:00Z", "2025-02-20T00:00:00Z",
        ]),
        "merchant_category": ["A"] * 4,
        "channel": ["web"] * 4,
        "country": ["ZZ"] * 4,
        "currency": ["USD"] * 4,
    })
    predictions = pd.DataFrame({
        "transaction_id": data["transaction_id"],
        "event_time": events,
        "upstream_score": [0.5] * 4,
        "route_action": ["review"] * 4,
        "split": ["train_oof", "train_oof", "validation", "test"],
    })
    data_path = tmp_path / "canonical.parquet"
    prediction_path = tmp_path / "predictions.parquet"
    output_path = tmp_path / "prompts.jsonl"
    data.to_parquet(data_path, index=False)
    predictions.to_parquet(prediction_path, index=False)
    command_build_prompts(Namespace(
        config=str(Path(__file__).resolve().parents[1] / "configs/base.yaml"),
        data=str(data_path), predictions=str(prediction_path), output=str(output_path),
        splits=["train_oof", "validation"], prompt_variant_name=None,
        prompt_variants=None,
    ))
    ids = [json.loads(line)["transaction_id"] for line in output_path.read_text().splitlines()]
    assert ids == ["mature", "validation"]
