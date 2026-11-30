from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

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
        return frame.apply(self.decide, axis=1).astype(str)


@dataclass(frozen=True)
class RouterSelection:
    policy: RouterPolicy
    review_rate: float
    upstream_block_rate: float
    fraud_value_covered_by_block_or_review: float
    legitimate_value_block_rate: float


def select_router_policy(
    validation: pd.DataFrame,
    *,
    block_threshold_candidates: list[float],
    review_lower_candidates: list[float],
    max_review_rate: float,
    max_legitimate_value_block_rate: float,
    burst_count_1h: int,
    high_amount: float,
) -> RouterSelection:
    """Select an auditable capacity policy on validation data only.

    The objective is fraud-value coverage by rows that are either blocked upstream or made
    eligible for review. Reviewer accuracy is deliberately absent because the router is frozen
    before candidate LLMs are compared.
    """
    required = {"upstream_score", "is_fraud", "amount"}
    if missing := required - set(validation.columns):
        raise ValueError(f"Router selection is missing columns: {sorted(missing)}")
    fraud_value = float(
        validation.loc[validation["is_fraud"].eq(1), "amount"].sum()
    )
    legitimate_value = float(
        validation.loc[validation["is_fraud"].eq(0), "amount"].sum()
    )
    best: tuple[tuple[float, float, float], RouterSelection] | None = None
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
            legitimate_block_value = float(
                validation.loc[blocked & validation["is_fraud"].eq(0), "amount"].sum()
            )
            legitimate_block_rate = (
                legitimate_block_value / legitimate_value if legitimate_value else 0.0
            )
            if (
                review_rate > max_review_rate
                or legitimate_block_rate > max_legitimate_value_block_rate
            ):
                continue
            covered = blocked | reviewed
            covered_fraud_value = float(
                validation.loc[covered & validation["is_fraud"].eq(1), "amount"].sum()
            )
            coverage = covered_fraud_value / fraud_value if fraud_value else 0.0
            selection = RouterSelection(
                policy=policy,
                review_rate=review_rate,
                upstream_block_rate=float(blocked.mean()),
                fraud_value_covered_by_block_or_review=coverage,
                legitimate_value_block_rate=legitimate_block_rate,
            )
            objective = (coverage, -review_rate, float(block_threshold))
            if best is None or objective > best[0]:
                best = (objective, selection)
    if best is None:
        raise ValueError("No router policy satisfies the declared validation constraints")
    return best[1]

