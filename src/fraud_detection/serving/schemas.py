from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FinalDecision(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"


class DecisionFramework(StrEnum):
    INTEGRATED_STATE_FIRST = "integrated_state_first"
    POST_ROUTE_AGENT = "post_route_agent"


class UpstreamAction(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    REVIEW = "review"


class DecisionSource(StrEnum):
    RULE = "rule"
    TRADITIONAL_MODEL = "traditional_model"
    LLM_REVIEW = "llm_review"
    UPSTREAM_ALLOW = "upstream_allow"
    UPSTREAM_BLOCK = "upstream_block"
    FALLBACK = "fallback"


class TransactionEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(min_length=1, max_length=128)
    event_time: datetime
    customer_id: str = Field(min_length=1, max_length=128)
    terminal_id: str = Field(min_length=1, max_length=128)
    amount: float = Field(ge=0, le=100_000_000)
    merchant_category: str = Field(min_length=1, max_length=128)
    channel: str = Field(min_length=1, max_length=64)
    # IEEE-CIS uses an anonymous address proxy and does not disclose currency.
    country: str = Field(min_length=2, max_length=64)
    currency: str = Field(default="USD", min_length=3, max_length=16)
    payment_method: str | None = Field(default=None, max_length=64)
    destination_id: str | None = Field(default=None, max_length=128)
    device_id: str | None = Field(default=None, max_length=128)

    @field_validator("event_time")
    @classmethod
    def timezone_is_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("event_time must be timezone-aware")
        return value


class RiskDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    current_transaction: TransactionEvent
    related_history: list[TransactionEvent] = Field(
        default_factory=list,
        max_length=1000,
        description=(
            "Offline/debug-only history. The production Redis evidence backend ignores this field."
        ),
    )
    upstream_metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def history_must_be_strictly_prior(self) -> RiskDecisionRequest:
        current = self.current_transaction
        if any(item.transaction_id == current.transaction_id for item in self.related_history):
            raise ValueError("current transaction must not appear in related_history")
        if any(item.event_time >= current.event_time for item in self.related_history):
            raise ValueError("related_history must contain only strictly prior events")
        return self


class PostRouteDecisionRequest(BaseModel):
    """Input for an agent service invoked after upstream routing is complete.

    The caller supplies the frozen upstream action and provenance, but never supplies
    customer history. The agent service loads trusted history only when the action is
    ``review``. An upstream allow or block is returned without an evidence-store or LLM call.
    """

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    current_transaction: TransactionEvent
    upstream_action: UpstreamAction
    upstream_score: float | None = Field(default=None, ge=0, le=1)
    upstream_rule_hits: list[str] = Field(default_factory=list, max_length=128)
    upstream_model_version: str = Field(min_length=1, max_length=128)
    upstream_policy_version: str = Field(min_length=1, max_length=128)
    upstream_latency_ms: float | None = Field(default=None, ge=0)
    upstream_metadata: dict[str, Any] = Field(default_factory=dict)


class StageLatency(BaseModel):
    state_read_ms: float = 0.0
    evidence_prepare_ms: float = 0.0
    rules_ms: float = 0.0
    traditional_model_ms: float = 0.0
    routing_ms: float = 0.0
    prompt_build_ms: float = 0.0
    llm_ms: float = 0.0
    response_policy_ms: float = 0.0
    external_upstream_ms: float | None = None
    total_ms: float = 0.0
    combined_total_ms: float | None = None


class UpstreamRouteResponse(BaseModel):
    request_id: str
    transaction_id: str
    upstream_action: UpstreamAction
    upstream_score: float | None = Field(default=None, ge=0, le=1)
    upstream_rule_hits: list[str] = Field(default_factory=list)
    upstream_model_version: str
    upstream_policy_version: str
    route_reason: str
    evidence_source: str
    evidence_version: str | None = None
    history_events: int = 0
    fallback_reason: str | None = None
    latency: StageLatency


class RiskDecisionResponse(BaseModel):
    request_id: str
    transaction_id: str
    framework: DecisionFramework
    decision: FinalDecision
    source: DecisionSource
    review_invoked: bool
    # Rules may terminate before the traditional model runs, so no model score exists.
    upstream_score: float | None = Field(default=None, ge=0, le=1)
    rule_hits: list[str] = Field(default_factory=list)
    risk_level: int | None = Field(default=None, ge=1, le=5)
    model_used: str | None = None
    prompt_version: str | None = None
    prompt_components: dict[str, bool] = Field(default_factory=dict)
    policy_version: str
    upstream_model_version: str | None = None
    upstream_policy_version: str | None = None
    evidence_source: str
    evidence_version: str | None = None
    history_events: int = 0
    retries: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    fallback_reason: str | None = None
    latency: StageLatency


class BatchRiskDecisionRequest(BaseModel):
    requests: list[RiskDecisionRequest] = Field(min_length=1, max_length=256)


class BatchRiskDecisionResponse(BaseModel):
    results: list[RiskDecisionResponse | None]
    errors: list[str | None]


class BatchPostRouteDecisionRequest(BaseModel):
    requests: list[PostRouteDecisionRequest] = Field(min_length=1, max_length=256)

