from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.evaluation.metrics import dollar_weighted_recall


def combine_policy_decisions(
    population: pd.DataFrame,
    review_decisions: pd.DataFrame,
) -> pd.DataFrame:
    """Compose the frozen router and LLM without letting the LLM undo blocks.

    ``population`` needs transaction_id, route_action, is_fraud, and amount.
    ``review_decisions`` needs transaction_id and llm_block for routed rows.
    """
    required_population = {"transaction_id", "route_action", "is_fraud", "amount"}
    required_review = {"transaction_id", "llm_block"}
    if missing := required_population - set(population):
        raise ValueError(f"Population is missing columns: {sorted(missing)}")
    if missing := required_review - set(review_decisions):
        raise ValueError(f"Review decisions are missing columns: {sorted(missing)}")

    review = review_decisions[list(required_review)].drop_duplicates("transaction_id")
    result = population.merge(review, on="transaction_id", how="left", validate="one_to_one")
    routed = result["route_action"].eq("review")
    if result.loc[routed, "llm_block"].isna().any():
        count = int(result.loc[routed, "llm_block"].isna().sum())
        raise ValueError(f"Missing LLM decisions for {count} reviewed transactions")
    llm_block = result["llm_block"].astype("boolean").fillna(False)
    result["final_block"] = result["route_action"].eq("block") | (
        routed & llm_block
    )
    return result


def evaluate_policy(decisions: pd.DataFrame) -> dict[str, Any]:
    """Evaluate transaction- and value-level behavior of the composed policy."""
    y_true = decisions["is_fraud"].astype(int).to_numpy()
    y_pred = decisions["final_block"].astype(int).to_numpy()
    amounts = decisions["amount"].astype(float).to_numpy()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    legitimate = y_true == 0
    legitimate_count = int(tn + fp)
    legitimate_value = float(amounts[legitimate].sum())
    declined_legitimate_value = float(amounts[legitimate & (y_pred == 1)].sum())
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "dollar_weighted_recall": dollar_weighted_recall(y_true, y_pred, amounts),
        "block_rate": float(y_pred.mean()),
        "legitimate_value_decline_rate": (
            declined_legitimate_value / legitimate_value if legitimate_value else float("nan")
        ),
        "legitimate_transaction_decline_rate": (
            float(fp / legitimate_count) if legitimate_count else float("nan")
        ),
        "specificity": float(tn / legitimate_count) if legitimate_count else float("nan"),
        "false_positive_rate": (
            float(fp / legitimate_count) if legitimate_count else float("nan")
        ),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
    }

