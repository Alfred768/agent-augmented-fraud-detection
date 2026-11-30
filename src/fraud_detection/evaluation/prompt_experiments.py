from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.evaluation.llm import attach_llm_decisions, evaluate_review_outputs
from fraud_detection.evaluation.pipeline import combine_policy_decisions, evaluate_policy


@dataclass(frozen=True)
class PromptPromotionGates:
    primary_metric: str = "dollar_weighted_recall"
    minimum_primary_lift_over_upstream: float = 0.01
    minimum_f1_lift_over_upstream: float = 0.0
    minimum_parse_success_rate: float = 0.995
    maximum_legitimate_value_decline_rate: float = 0.01
    maximum_mean_prompt_tokens: float = 7000
    maximum_p95_latency_s: float | None = None


def evaluate_prompt_variants(
    population: pd.DataFrame,
    outputs_by_variant: dict[str, pd.DataFrame],
    *,
    block_at_or_above: int = 4,
    invalid_fallback: str = "allow",
) -> dict[str, Any]:
    """Evaluate prompt variants with frozen weights, cohort, parser, and action policy."""
    if not outputs_by_variant:
        raise ValueError("At least one prompt variant output is required")
    validation = population.copy()
    expected_ids = set(
        validation.loc[validation["route_action"].eq("review"), "transaction_id"].astype(str)
    )
    upstream_decisions = validation.copy()
    upstream_decisions["final_block"] = upstream_decisions["route_action"].eq("block")
    report: dict[str, Any] = {
        "upstream_only": evaluate_policy(upstream_decisions),
        "review_transaction_count": len(expected_ids),
        "variants": {},
    }

    for name, outputs in outputs_by_variant.items():
        _validate_variant_outputs(name, outputs, expected_ids)
        reviewed = attach_llm_decisions(
            outputs,
            block_at_or_above=block_at_or_above,
            invalid_fallback=invalid_fallback,
        )
        composed = combine_policy_decisions(validation, reviewed)
        latency = outputs["latency_s"].astype(float)
        prompt_tokens = outputs["prompt_tokens"].astype(float)
        report["variants"][name] = {
            "reviewer": evaluate_review_outputs(
                outputs, block_at_or_above=block_at_or_above
            ),
            "population": evaluate_policy(composed),
            "serving": {
                "mean_prompt_tokens": float(prompt_tokens.mean()),
                "p50_latency_s": float(latency.quantile(0.50)),
                "p95_latency_s": float(latency.quantile(0.95)),
                "p99_latency_s": float(latency.quantile(0.99)),
            },
        }
    return report


def select_prompt_or_recommend_post_training(
    report: dict[str, Any],
    gates: PromptPromotionGates,
) -> dict[str, Any]:
    """Select the best passing prompt and state whether quality justifies post-training."""
    upstream = report["upstream_only"]
    candidates: list[tuple[float, float, str]] = []
    failures: dict[str, list[str]] = {}
    for name, result in report["variants"].items():
        reasons = _gate_failures(result, gates)
        failures[name] = reasons
        if not reasons:
            population = result["population"]
            candidates.append(
                (
                    float(population[gates.primary_metric]),
                    float(population["f1"]),
                    name,
                )
            )

    if not candidates:
        return {
            "selected_prompt": None,
            "prompt_only_satisfies_quality_gate": False,
            "next_step": "repair_prompt_or_serving_failures_before_post_training",
            "gate_failures": failures,
        }

    _, _, selected = max(candidates)
    selected_metrics = report["variants"][selected]["population"]
    primary_lift = float(
        selected_metrics[gates.primary_metric] - upstream[gates.primary_metric]
    )
    f1_lift = float(selected_metrics["f1"] - upstream["f1"])
    sufficient = (
        primary_lift >= gates.minimum_primary_lift_over_upstream
        and f1_lift >= gates.minimum_f1_lift_over_upstream
    )
    return {
        "selected_prompt": selected,
        "prompt_only_satisfies_quality_gate": sufficient,
        "next_step": (
            "freeze_prompt_and_skip_quality_driven_post_training"
            if sufficient
            else "run_post_training_experiment_with_the_selected_prompt"
        ),
        "primary_metric": gates.primary_metric,
        "primary_lift_over_upstream": primary_lift,
        "f1_lift_over_upstream": f1_lift,
        "gate_failures": failures,
    }


def risk_level_transition(
    baseline_outputs: pd.DataFrame,
    candidate_outputs: pd.DataFrame,
) -> pd.DataFrame:
    """Show how a prompt change moves the same transactions between risk levels."""
    baseline = attach_llm_decisions(baseline_outputs)[
        ["transaction_id", "risk_level"]
    ].rename(columns={"risk_level": "baseline_risk_level"})
    candidate = attach_llm_decisions(candidate_outputs)[
        ["transaction_id", "risk_level"]
    ].rename(columns={"risk_level": "candidate_risk_level"})
    paired = baseline.merge(candidate, on="transaction_id", validate="one_to_one")
    return pd.crosstab(
        paired["baseline_risk_level"].fillna("invalid"),
        paired["candidate_risk_level"].fillna("invalid"),
        dropna=False,
    )


def _validate_variant_outputs(
    name: str,
    outputs: pd.DataFrame,
    expected_ids: set[str],
) -> None:
    required = {
        "transaction_id",
        "ground_truth",
        "amount",
        "response",
        "latency_s",
        "prompt_tokens",
    }
    if missing := required - set(outputs):
        raise ValueError(f"Prompt variant {name} is missing columns: {sorted(missing)}")
    if outputs["transaction_id"].duplicated().any():
        raise ValueError(f"Prompt variant {name} contains duplicate transaction IDs")
    actual_ids = set(outputs["transaction_id"].astype(str))
    if actual_ids != expected_ids:
        raise ValueError(
            f"Prompt variant {name} cohort mismatch: "
            f"missing={len(expected_ids - actual_ids)}, extra={len(actual_ids - expected_ids)}"
        )
    if not np.isfinite(outputs["latency_s"].astype(float)).all():
        raise ValueError(f"Prompt variant {name} has invalid latency values")


def _gate_failures(
    result: dict[str, Any], gates: PromptPromotionGates
) -> list[str]:
    reasons: list[str] = []
    reviewer = result["reviewer"]
    population = result["population"]
    serving = result["serving"]
    if reviewer["parse_success_rate"] < gates.minimum_parse_success_rate:
        reasons.append("parse_success_rate")
    if (
        population["legitimate_value_decline_rate"]
        > gates.maximum_legitimate_value_decline_rate
    ):
        reasons.append("legitimate_value_decline_rate")
    if serving["mean_prompt_tokens"] > gates.maximum_mean_prompt_tokens:
        reasons.append("mean_prompt_tokens")
    if (
        gates.maximum_p95_latency_s is not None
        and serving["p95_latency_s"] > gates.maximum_p95_latency_s
    ):
        reasons.append("p95_latency_s")
    return reasons
