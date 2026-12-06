from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from fraud_detection.data import CANONICAL_COLUMNS
from fraud_detection.prompts.render import render_review_prompts
from fraud_detection.serving.prompt import FraudPromptBuilder, PromptComponents


CALIBRATION_TARGETS = (
    (0, 0.15, 1, "low-score matured legitimate"),
    (0, 0.75, 2, "typical reviewed legitimate"),
    (0, 0.98, 3, "hard-negative matured legitimate"),
    (1, 0.50, 4, "matured fraud with moderate upstream evidence"),
    (1, 0.95, 5, "high-confidence matured fraud"),
)


def build_matured_calibration_examples(
    *,
    canonical_data_path: str | Path,
    predictions_path: str | Path,
    guidance_path: str | Path,
    seed_calibration_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    prompt_version: str = "onramp-context-v3",
    target_input_tokens: int = 7000,
    history_size: int = 1000,
    maximum_history_events_per_example: int = 2,
) -> dict[str, Any]:
    """Build deterministic few-shot examples from matured train_oof review rows only."""
    canonical_data_path = Path(canonical_data_path)
    predictions_path = Path(predictions_path)
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)

    predictions = pd.read_parquet(predictions_path)
    required_predictions = {
        "transaction_id",
        "event_time",
        "upstream_score",
        "route_action",
        "split",
    }
    if missing := required_predictions - set(predictions):
        raise ValueError(f"Predictions are missing columns: {sorted(missing)}")
    predictions = predictions.copy()
    predictions["transaction_id"] = predictions["transaction_id"].astype(str)
    predictions["event_time"] = pd.to_datetime(predictions["event_time"], utc=True)
    validation_start = predictions.loc[
        predictions["split"].eq("validation"), "event_time"
    ].min()
    if pd.isna(validation_start):
        raise ValueError("Validation rows are required to establish label maturity")

    available = set(pq.ParquetFile(canonical_data_path).schema.names)
    prompt_columns = [
        column
        for column in (
            *CANONICAL_COLUMNS,
            "payment_method",
            "destination_id",
            "device_id",
        )
        if column in available
    ]
    raw = pd.read_parquet(
        canonical_data_path,
        columns=prompt_columns,
        filters=[("event_time", "<=", validation_start)],
    )
    raw["transaction_id"] = raw["transaction_id"].astype(str)
    raw["event_time"] = pd.to_datetime(raw["event_time"], utc=True)
    raw["label_available_time"] = pd.to_datetime(
        raw["label_available_time"], utc=True
    )

    labels = raw[
        ["transaction_id", "is_fraud", "label_available_time"]
    ].copy()
    eligible = predictions.loc[
        predictions["split"].eq("train_oof")
        & predictions["route_action"].eq("review")
    ].merge(labels, on="transaction_id", how="inner", validate="one_to_one")
    eligible = eligible.loc[
        eligible["label_available_time"].le(validation_start)
    ].copy()
    if eligible.empty:
        raise ValueError("No matured train_oof review rows are available for calibration")
    if not {0, 1} <= set(eligible["is_fraud"].astype(int).unique()):
        raise ValueError("Matured calibration candidates need both label classes")

    selections: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for label, quantile, risk_level, rationale in CALIBRATION_TARGETS:
        group = eligible.loc[eligible["is_fraud"].eq(label)].copy()
        target_score = float(group["upstream_score"].astype(float).quantile(quantile))
        group["score_distance"] = (
            group["upstream_score"].astype(float) - target_score
        ).abs()
        group = group.loc[~group["transaction_id"].isin(used_ids)].sort_values(
            ["score_distance", "event_time", "transaction_id"],
            kind="mergesort",
        )
        if group.empty:
            raise ValueError(
                f"Not enough unique matured rows to build risk level {risk_level}"
            )
        selected = group.iloc[0]
        transaction_id = str(selected["transaction_id"])
        used_ids.add(transaction_id)
        selections.append(
            {
                "transaction_id": transaction_id,
                "label": int(label),
                "risk_level": int(risk_level),
                "upstream_score": float(selected["upstream_score"]),
                "score_quantile_target": float(quantile),
                "rationale": rationale,
                "label_available_time": selected["label_available_time"].isoformat(),
            }
        )

    selected_ids = {item["transaction_id"] for item in selections}
    selected_predictions = predictions.loc[
        predictions["transaction_id"].isin(selected_ids)
    ].copy()
    if len(selected_predictions) != len(selected_ids):
        raise ValueError("Selected calibration IDs do not map one-to-one to predictions")

    builder = FraudPromptBuilder(
        guidance_path,
        seed_calibration_path,
        prompt_version=prompt_version,
        target_input_tokens=target_input_tokens,
        components=PromptComponents(
            include_history=True,
            include_historical_summary=True,
            include_guidance=True,
            include_calibration_examples=False,
            include_upstream_context=True,
        ),
    )
    rendered = render_review_prompts(
        raw,
        selected_predictions,
        prompt_builder=builder,
        history_size=history_size,
    )
    rendered_by_id = {str(row["transaction_id"]): row for row in rendered}
    if set(rendered_by_id) != selected_ids:
        raise ValueError("Rendered calibration cohort differs from selected IDs")

    examples: list[dict[str, Any]] = []
    for selection in sorted(selections, key=lambda item: item["risk_level"]):
        row = rendered_by_id[selection["transaction_id"]]
        payload = json.loads(row["messages"][-1]["content"])
        history = payload.get("strictly_prior_transactions", [])
        payload["strictly_prior_transactions"] = history[
            -maximum_history_events_per_example:
        ]
        serialized = json.dumps(payload, sort_keys=True)
        if "is_fraud" in serialized or "ground_truth" in serialized:
            raise ValueError("A calibration label leaked into model-visible input")
        examples.append(
            {
                "input": payload,
                "output": f"RISK_LEVEL: {selection['risk_level']}",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(examples, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "prompt_version": prompt_version,
        "source_split": "train_oof",
        "validation_start": validation_start.isoformat(),
        "maturity_rule": "label_available_time <= validation_start",
        "eligible_rows": int(len(eligible)),
        "example_count": len(examples),
        "maximum_history_events_per_example": maximum_history_events_per_example,
        "selection": selections,
        "examples_sha256": _sha256(output_path),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
