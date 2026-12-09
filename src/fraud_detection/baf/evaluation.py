from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detection.evaluation.llm import parse_risk_level


def evaluate_baf_reviewer(
    population: pd.DataFrame,
    outputs: pd.DataFrame,
    *,
    block_at_or_above: int = 5,
    invalid_fallback: str = "allow",
) -> dict[str, Any]:
    """Evaluate one reviewer on the routed cohort and the complete application population."""
    required_population = {
        "application_id",
        "is_fraud",
        "route_action",
        "upstream_score",
        "upstream_only_block",
    }
    if missing := required_population - set(population.columns):
        raise ValueError(f"BAF population is missing columns: {sorted(missing)}")
    if not 1 <= block_at_or_above <= 5:
        raise ValueError("block_at_or_above must be within 1..5")
    if invalid_fallback not in {"allow", "block"}:
        raise ValueError("invalid_fallback must be 'allow' or 'block'")
    review = population.loc[population["route_action"].eq("review")]
    expected_ids = set(review["application_id"].astype(str))
    observed_ids = set(outputs["application_id"].astype(str))
    if expected_ids != observed_ids or outputs["application_id"].duplicated().any():
        raise ValueError("Reviewer output IDs do not match the frozen BAF review cohort")

    parsed = outputs[["application_id", "response"]].copy()
    parsed["risk_level"] = parsed["response"].map(parse_risk_level)
    parsed["valid"] = parsed["risk_level"].notna()
    fallback_block = invalid_fallback == "block"
    parsed["llm_block"] = np.where(
        parsed["valid"],
        parsed["risk_level"].ge(block_at_or_above),
        fallback_block,
    ).astype(bool)
    decisions = population.merge(
        parsed[["application_id", "risk_level", "valid", "llm_block"]],
        on="application_id",
        how="left",
        validate="one_to_one",
    )
    decisions["final_block"] = decisions["route_action"].eq("block") | (
        decisions["route_action"].eq("review")
        & decisions["llm_block"].fillna(fallback_block).astype(bool)
    )
    full = _binary_metrics(decisions["is_fraud"], decisions["final_block"])
    upstream = _binary_metrics(decisions["is_fraud"], decisions["upstream_only_block"].astype(bool))
    reviewer_rows = decisions.loc[decisions["route_action"].eq("review")].copy()
    valid_reviewer = reviewer_rows.loc[reviewer_rows["valid"].fillna(False)]
    reviewer: dict[str, Any] = {
        "rows": len(reviewer_rows),
        "parse_success_rate": float(reviewer_rows["valid"].fillna(False).mean()),
        "risk_level_distribution": {
            str(int(level)): int(count)
            for level, count in reviewer_rows["risk_level"].value_counts().sort_index().items()
        },
        "roc_auc": None,
        "average_precision": None,
        "mean_prompt_tokens": (
            float(outputs["prompt_tokens"].mean()) if "prompt_tokens" in outputs else None
        ),
        "p95_latency_s": (
            float(outputs["latency_s"].quantile(0.95)) if "latency_s" in outputs else None
        ),
    }
    if valid_reviewer["is_fraud"].nunique() == 2:
        reviewer["roc_auc"] = float(
            roc_auc_score(valid_reviewer["is_fraud"], valid_reviewer["risk_level"])
        )
        reviewer["average_precision"] = float(
            average_precision_score(valid_reviewer["is_fraud"], valid_reviewer["risk_level"])
        )
    return {
        "upstream_only": upstream,
        "combined_policy": full,
        "reviewer": reviewer,
        "review_rate": float(decisions["route_action"].eq("review").mean()),
        "block_at_or_above": int(block_at_or_above),
        "invalid_fallback": invalid_fallback,
    }


def _binary_metrics(labels: pd.Series, predictions: pd.Series) -> dict[str, float]:
    y = labels.astype(int).to_numpy()
    pred = predictions.astype(bool).astype(int).to_numpy()
    legitimate = y == 0
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "legitimate_application_decline_rate": float(pred[legitimate].mean()),
        "block_rate": float(pred.mean()),
    }
