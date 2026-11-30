from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from fraud_detection.serving.features import PreparedEvidence
from fraud_detection.serving.schemas import RiskDecisionRequest


@dataclass(frozen=True)
class RuleEngineConfig:
    hard_amount_limit: float = 20_000.0
    burst_count_10m: int = 8
    blocked_countries: frozenset[str] = field(default_factory=frozenset)
    blocked_payment_methods: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class RuleResult:
    block: bool
    hits: tuple[str, ...]


class RuleEngine:
    def __init__(self, config: RuleEngineConfig) -> None:
        self.config = config

    def evaluate(self, request: RiskDecisionRequest) -> RuleResult:
        return self._evaluate(request.current_transaction, request.related_history)

    def evaluate_prepared(self, evidence: PreparedEvidence) -> RuleResult:
        return self._evaluate(evidence.current_transaction, evidence.related_history)

    def _evaluate(self, current, history) -> RuleResult:
        hits: list[str] = []
        if current.amount >= self.config.hard_amount_limit:
            hits.append("hard_amount_limit")
        if current.country in self.config.blocked_countries:
            hits.append("blocked_country")
        if (
            current.payment_method is not None
            and current.payment_method in self.config.blocked_payment_methods
        ):
            hits.append("blocked_payment_method")
        cutoff = pd.Timestamp(current.event_time) - pd.Timedelta(minutes=10)
        recent_count = sum(
            item.customer_id == current.customer_id and pd.Timestamp(item.event_time) >= cutoff
            for item in history
        )
        if recent_count >= self.config.burst_count_10m:
            hits.append("customer_velocity_10m")
        return RuleResult(block=bool(hits), hits=tuple(hits))

