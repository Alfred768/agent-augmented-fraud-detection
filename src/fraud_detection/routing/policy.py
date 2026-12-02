from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd


class RouteAction(StrEnum):
    ALLOW = "allow"
    REVIEW = "review"
    BLOCK = "block"


@dataclass(frozen=True)
class RouterPolicy:
    upstream_block_threshold: float = 0.90
    review_score_lower: float = 0.12
    review_score_upper: float = 0.90
    burst_count_1h: int = 4
    high_amount: float = 900.0

    def decide(self, row: pd.Series) -> RouteAction:
        score = float(row["upstream_score"])
        if score >= self.upstream_block_threshold:
            return RouteAction.BLOCK
        behavioral_trigger = (
            float(row.get("customer_prior_count_1h", 0)) >= self.burst_count_1h
            or float(row.get("amount", 0.0)) >= self.high_amount
        )
        if self.review_score_lower <= score < self.review_score_upper or behavioral_trigger:
            return RouteAction.REVIEW
        return RouteAction.ALLOW

    def apply(self, frame: pd.DataFrame) -> pd.Series:
        scores = frame["upstream_score"].astype(float)
        blocked = scores.ge(self.upstream_block_threshold)
        customer_counts = frame.get(
            "customer_prior_count_1h", pd.Series(0, index=frame.index)
        ).astype(float)
        amounts = frame.get("amount", pd.Series(0.0, index=frame.index)).astype(float)
        behavioral_trigger = customer_counts.ge(self.burst_count_1h) | amounts.ge(
            self.high_amount
        )
        reviewed = ~blocked & (
            scores.ge(self.review_score_lower) | behavioral_trigger
        )
        actions = np.select(
            [blocked.to_numpy(), reviewed.to_numpy()],
            [RouteAction.BLOCK.value, RouteAction.REVIEW.value],
            default=RouteAction.ALLOW.value,
        )
        return pd.Series(actions, index=frame.index, dtype="string").astype(str)


@dataclass(frozen=True)
class RouterSelection:
    policy: RouterPolicy
    review_rate: float
    upstream_block_rate: float
    fraud_value_covered_by_block_or_review: float
    fraud_count_covered_by_block_or_review: float
    legitimate_value_block_rate: float
    block_precision: float | None


def quantile_threshold_candidates(
    scores: pd.Series | np.ndarray,
    quantiles: list[float],
) -> list[float]:
    """Convert validation score quantiles into observed, calibrated thresholds."""
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Router scores must be finite")
    if not quantiles or any(value <= 0 or value > 1 for value in quantiles):
        raise ValueError("Router quantiles must be greater than zero and at most one")
    thresholds = {
        (
            float(np.nextafter(values.max(), np.inf))
            if value == 1.0
            else float(np.quantile(values, value))
        )
        for value in quantiles
    }
    return sorted(thresholds)


def select_router_policy(
    validation: pd.DataFrame,
    *,
    block_threshold_candidates: list[float],
    review_lower_candidates: list[float],
    max_review_rate: float,
    review_periods: pd.Series | None = None,
    max_legitimate_value_block_rate: float,
    minimum_fraud_count_coverage: float,
    minimum_block_precision: float,
    burst_count_1h: int,
    high_amount: float,
) -> RouterSelection:
    """Select an auditable capacity policy on validation data only.

    The objective prioritizes the number of fraud rows reached by block or review,
    then their value. Reviewer accuracy is absent because the router is frozen
    before candidate LLMs are compared.
    """
    required = {"upstream_score", "is_fraud", "amount"}
    if missing := required - set(validation.columns):
        raise ValueError(f"Router selection is missing columns: {sorted(missing)}")
    if review_periods is not None and (
        not review_periods.index.equals(validation.index) or review_periods.isna().any()
    ):
        raise ValueError("Review periods must align with validation rows and contain no nulls")
    fraud_value = float(
        validation.loc[validation["is_fraud"].eq(1), "amount"].sum()
    )
    fraud_rows = int(validation["is_fraud"].eq(1).sum())
    legitimate_value = float(
        validation.loc[validation["is_fraud"].eq(0), "amount"].sum()
    )
    best: tuple[tuple[float, float, float, float], RouterSelection] | None = None
    audits: list[dict[str, float | None | list[str]]] = []
    for block_threshold in block_threshold_candidates:
        for review_lower in review_lower_candidates:
            if review_lower >= block_threshold:
                continue
            policy = RouterPolicy(
                upstream_block_threshold=float(block_threshold),
                review_score_lower=float(review_lower),
                review_score_upper=float(block_threshold),
                burst_count_1h=burst_count_1h,
                high_amount=high_amount,
            )
            actions = policy.apply(validation)
            reviewed = actions.eq(RouteAction.REVIEW.value)
            blocked = actions.eq(RouteAction.BLOCK.value)
            review_rate = float(reviewed.mean())
            maximum_period_review_rate = (
                float(reviewed.groupby(review_periods).mean().max())
                if review_periods is not None else review_rate
            )
            legitimate_block_value = float(
                validation.loc[blocked & validation["is_fraud"].eq(0), "amount"].sum()
            )
            legitimate_block_rate = (
                legitimate_block_value / legitimate_value if legitimate_value else 0.0
            )
            blocked_fraud_rows = int((blocked & validation["is_fraud"].eq(1)).sum())
            blocked_rows = int(blocked.sum())
            block_precision = blocked_fraud_rows / blocked_rows if blocked_rows else None
            covered = blocked | reviewed
            covered_fraud_rows = int((covered & validation["is_fraud"].eq(1)).sum())
            count_coverage = covered_fraud_rows / fraud_rows if fraud_rows else 0.0
            covered_fraud_value = float(
                validation.loc[covered & validation["is_fraud"].eq(1), "amount"].sum()
            )
            coverage = covered_fraud_value / fraud_value if fraud_value else 0.0
            violations = []
            if review_rate > max_review_rate:
                violations.append("max_review_rate")
            if maximum_period_review_rate > max_review_rate:
                violations.append("max_period_review_rate")
            if legitimate_block_rate > max_legitimate_value_block_rate:
                violations.append("max_legitimate_value_block_rate")
            if count_coverage < minimum_fraud_count_coverage:
                violations.append("minimum_fraud_count_coverage")
            if block_precision is not None and block_precision < minimum_block_precision:
                violations.append("minimum_block_precision")
            audits.append(
                {
                    "block_threshold": float(block_threshold),
                    "review_lower": float(review_lower),
                    "review_rate": review_rate,
                    "max_period_review_rate": maximum_period_review_rate,
                    "fraud_value_coverage": coverage,
                    "fraud_count_coverage": count_coverage,
                    "legitimate_value_block_rate": legitimate_block_rate,
                    "block_precision": block_precision,
                    "violations": violations,
                }
            )
            if violations:
                continue
            selection = RouterSelection(
                policy=policy,
                review_rate=review_rate,
                upstream_block_rate=float(blocked.mean()),
                fraud_value_covered_by_block_or_review=coverage,
                fraud_count_covered_by_block_or_review=count_coverage,
                legitimate_value_block_rate=legitimate_block_rate,
                block_precision=block_precision,
            )
            objective = (
                count_coverage,
                coverage,
                -review_rate,
                float(block_threshold),
            )
            if best is None or objective > best[0]:
                best = (objective, selection)
    if best is None:
        if not audits:
            raise ValueError("No valid router threshold pairs were generated")
        closest = max(
            audits,
            key=lambda audit: (
                -len(audit["violations"]),
                float(audit["fraud_value_coverage"]),
                float(audit["fraud_count_coverage"]),
                -float(audit["review_rate"]),
            ),
        )
        raise ValueError(
            "No router policy satisfies the declared validation constraints. "
            f"Closest candidate: {closest}"
        )
    return best[1]

