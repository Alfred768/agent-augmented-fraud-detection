from __future__ import annotations

import re
from typing import Any

import pandas as pd

from fraud_detection.evaluation.metrics import evaluate_scores


def parse_risk_level(text: str) -> int | None:
    """Parse the deliberately narrow reviewer output contract.

    Valid output is exactly ``RISK_LEVEL: N`` with an integer from 1 through 5.
    Markdown fences, explanations, floats, and additional fields are rejected rather
    than silently repaired.
    """
    match = re.fullmatch(r"RISK_LEVEL:\s*([1-5])", text.strip())
    return int(match.group(1)) if match else None


def evaluate_review_outputs(
    outputs: pd.DataFrame,
    block_at_or_above: int = 4,
) -> dict[str, Any]:
    """Evaluate LLM responses on a routed cohort.

    Expected columns are ``ground_truth``, ``amount``, and ``response``. Invalid
    outputs are treated as non-blocking for detection metrics and reported
    separately; a production fallback policy should be evaluated end to end.
    """
    required = {"ground_truth", "amount", "response"}
    missing = required - set(outputs)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    levels = outputs["response"].map(parse_risk_level)
    valid = levels.notna()
    scores = levels.fillna(1).astype(float).to_numpy() / 5.0
    threshold = block_at_or_above / 5.0
    metrics = evaluate_scores(
        outputs["ground_truth"].to_numpy(),
        scores,
        outputs["amount"].to_numpy(),
        threshold,
    )
    metrics.update(
        {
            "parse_success_rate": float(valid.mean()),
            "invalid_output_count": int((~valid).sum()),
            "mean_risk_level_on_valid": (
                float(levels.loc[valid].mean()) if bool(valid.any()) else float("nan")
            ),
        }
    )
    return metrics


def attach_llm_decisions(
    outputs: pd.DataFrame,
    block_at_or_above: int = 4,
    invalid_fallback: str = "allow",
) -> pd.DataFrame:
    """Add parsed risk levels and deterministic reviewer decisions."""
    if invalid_fallback not in {"allow", "block"}:
        raise ValueError("invalid_fallback must be 'allow' or 'block'")
    result = outputs.copy()
    result["risk_level"] = result["response"].map(parse_risk_level)
    result["llm_valid"] = result["risk_level"].notna()
    result["llm_block"] = result["risk_level"].ge(block_at_or_above)
    result.loc[~result["llm_valid"], "llm_block"] = invalid_fallback == "block"
    result["llm_block"] = result["llm_block"].astype(bool)
    return result

