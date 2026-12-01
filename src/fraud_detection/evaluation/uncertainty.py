from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from fraud_detection.evaluation.pipeline import evaluate_policy


def paired_group_bootstrap(
    frame: pd.DataFrame,
    *,
    decision_columns: Mapping[str, str],
    group_column: str,
    n_replicates: int = 1000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Paired bootstrap of multiple policies by customer or time-block group."""
    required = {"is_fraud", "amount", group_column, *decision_columns.values()}
    if missing := required - set(frame.columns):
        raise ValueError(f"Bootstrap frame is missing columns: {sorted(missing)}")
    groups = frame[group_column].dropna().unique()
    if len(groups) < 2:
        raise ValueError("At least two non-null groups are required for bootstrap")
    grouped = {key: value for key, value in frame.groupby(group_column, sort=False)}
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for replicate in range(n_replicates):
        sampled_keys = rng.choice(groups, size=len(groups), replace=True)
        sampled = pd.concat(
            [grouped[key] for key in sampled_keys], ignore_index=True
        )
        for system, decision_column in decision_columns.items():
            decisions = sampled[["is_fraud", "amount", decision_column]].rename(
                columns={decision_column: "final_block"}
            )
            metrics = evaluate_policy(decisions)
            rows.append({"replicate": replicate, "system": system, **metrics})
    return pd.DataFrame(rows)


def summarize_bootstrap(
    samples: pd.DataFrame,
    *,
    metrics: tuple[str, ...] = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "dollar_weighted_recall",
        "false_positive_rate",
        "legitimate_value_decline_rate",
    ),
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for system, group in samples.groupby("system", sort=False):
        for metric in metrics:
            values = group[metric].astype(float).dropna()
            rows.append(
                {
                    "system": system,
                    "metric": metric,
                    "median": float(values.median()),
                    "lower_95": float(values.quantile(0.025)),
                    "upper_95": float(values.quantile(0.975)),
                }
            )
    return pd.DataFrame(rows)

