from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from fraud_detection.serving import orchestrator as orchestrator_module
from fraud_detection.serving.llm import LLMReviewFailure, LLMReviewResult
from fraud_detection.serving.orchestrator import DecisionPolicy, FraudDecisionOrchestrator
from fraud_detection.serving.prompt import FraudPromptBuilder
from fraud_detection.serving.rules import RuleEngine, RuleEngineConfig
from fraud_detection.serving.schemas import (
    DecisionFramework,
    DecisionSource,
    FinalDecision,
    PostRouteDecisionRequest,
    RiskDecisionRequest,
    TransactionEvent,
    UpstreamAction,
)
from fraud_detection.serving.state import (
    EvidenceStoreError,
    InMemoryEvidenceStore,
    RequestEvidenceStore,
)


class FixedModel:
    model_version = "test-model"

    def __init__(self, score: float) -> None:
        self.score = score
        self.calls = 0

    def predict_score(self, features: pd.DataFrame) -> float:
        self.calls += 1
        return self.score


class FixedReviewer:
    def __init__(self, risk_level: int = 5, failure: bool = False) -> None:
        self.risk_level = risk_level
        self.failure = failure
        self.calls = 0

    async def review(self, prompt):
        self.calls += 1
        if self.failure:
            raise LLMReviewFailure("timeout", attempts=2, elapsed_ms=12.5)
        return LLMReviewResult(
            risk_level=self.risk_level,
            raw_response=f"RISK_LEVEL: {self.risk_level}",
            model_used="qwen-test",
            elapsed_ms=10.0,
            retries=0,
            prompt_tokens=100,
            completion_tokens=4,
        )


def _request(amount: float = 100.0) -> RiskDecisionRequest:
    now = datetime(2026, 1, 2, tzinfo=UTC)
    prior = TransactionEvent(
        transaction_id="prior",
        event_time=now - timedelta(days=1),
        customer_id="customer",
        terminal_id="terminal-a",
        amount=20,
        merchant_category="grocery",
        channel="web",
        country="US",
    )
    current = TransactionEvent(
        transaction_id="current",
        event_time=now,
        customer_id="customer",
        terminal_id="terminal-b",
        amount=amount,
        merchant_category="digital_goods",
        channel="web",
        country="US",
    )
    return RiskDecisionRequest(
        request_id="request", current_transaction=current, related_history=[prior]
    )


def _post_route_request(action: UpstreamAction) -> PostRouteDecisionRequest:
    base = _request()
    return PostRouteDecisionRequest(
        request_id="post-route-request",
        current_transaction=base.current_transaction,
        upstream_action=action,
        upstream_score=0.5,
        upstream_rule_hits=[],
        upstream_model_version="upstream-model-v1",
        upstream_policy_version="upstream-router-v1",
        upstream_latency_ms=7.5,
    )


def _orchestrator(
    tmp_path,
    model,
    reviewer,
    *,
    hard_limit: float = 20_000,
    evidence_store=None,
):
    guidance = tmp_path / "guidance.md"
    examples = tmp_path / "examples.json"
    guidance.write_text("Assess supplied evidence only.", encoding="utf-8")
    examples.write_text(json.dumps([]), encoding="utf-8")
    return FraudDecisionOrchestrator(
        model=model,
        rules=RuleEngine(RuleEngineConfig(hard_amount_limit=hard_limit)),
        reviewer=reviewer,
        prompt_builder=FraudPromptBuilder(
            guidance, examples, prompt_version="test-v1", target_input_tokens=7000
        ),
        policy=DecisionPolicy(
            policy_version="test-policy",
            upstream_block_threshold=0.9,
            review_score_lower=0.1,
            review_score_upper=0.9,
            review_risk_level_threshold=4,
            review_burst_count_1h=4,
            review_high_amount=900,
            evidence_failure_action=FinalDecision.BLOCK,
        ),
        evidence_store=evidence_store or RequestEvidenceStore(),
    )


def test_rule_block_skips_model_and_reviewer(tmp_path) -> None:
    model = FixedModel(0.5)
    reviewer = FixedReviewer()
    result = asyncio.run(
        _orchestrator(tmp_path, model, reviewer, hard_limit=50).decide(_request(100))
    )
    assert result.decision == FinalDecision.BLOCK
    assert result.source == DecisionSource.RULE
    assert result.upstream_score is None
    assert model.calls == 0
    assert reviewer.calls == 0


def test_reviewer_can_add_but_is_not_needed_to_preserve_upstream_block(tmp_path) -> None:
    blocked_model = FixedModel(0.95)
    reviewer = FixedReviewer(risk_level=1)
    blocked = asyncio.run(
        _orchestrator(tmp_path, blocked_model, reviewer).decide(_request())
    )
    assert blocked.decision == FinalDecision.BLOCK
    assert blocked.source == DecisionSource.TRADITIONAL_MODEL
    assert reviewer.calls == 0

    review_model = FixedModel(0.5)
    reviewer = FixedReviewer(risk_level=5)
    reviewed = asyncio.run(
        _orchestrator(tmp_path, review_model, reviewer).decide(_request())
    )
    assert reviewed.decision == FinalDecision.BLOCK
    assert reviewed.source == DecisionSource.LLM_REVIEW


def test_review_failure_falls_back_to_upstream_allow(tmp_path) -> None:
    result = asyncio.run(
        _orchestrator(tmp_path, FixedModel(0.5), FixedReviewer(failure=True)).decide(
            _request()
        )
    )
    assert result.decision == FinalDecision.ALLOW
    assert result.source == DecisionSource.FALLBACK
    assert result.fallback_reason == "timeout"
    assert result.latency.llm_ms == 12.5


def test_request_rejects_current_or_future_history() -> None:
    request = _request()
    current = request.current_transaction
    with pytest.raises(ValueError, match="current transaction"):
        RiskDecisionRequest(
            request_id="bad",
            current_transaction=current,
            related_history=[current],
        )


def test_online_store_ignores_caller_supplied_history(tmp_path) -> None:
    request = _request()
    orchestrator = _orchestrator(
        tmp_path,
        FixedModel(0.01),
        FixedReviewer(),
        evidence_store=InMemoryEvidenceStore(),
    )
    result = asyncio.run(orchestrator.decide(request))
    assert result.decision == FinalDecision.ALLOW
    assert result.evidence_source == "memory"
    assert result.history_events == 0
    assert result.latency.state_read_ms >= 0
    assert result.latency.evidence_prepare_ms >= 0


def test_evidence_store_failure_uses_explicit_policy(tmp_path) -> None:
    class FailingStore:
        async def load(self, request):
            raise EvidenceStoreError("state_unavailable")

        async def close(self):
            return None

    result = asyncio.run(
        _orchestrator(
            tmp_path,
            FixedModel(0.01),
            FixedReviewer(),
            evidence_store=FailingStore(),
        ).decide(_request())
    )
    assert result.decision == FinalDecision.BLOCK
    assert result.source == DecisionSource.FALLBACK
    assert result.fallback_reason == "state_unavailable"
    assert result.evidence_source == "unavailable"


def test_review_path_prepares_evidence_exactly_once(tmp_path, monkeypatch) -> None:
    original = orchestrator_module.prepare_online_evidence
    calls = 0

    def counted_prepare(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(orchestrator_module, "prepare_online_evidence", counted_prepare)
    result = asyncio.run(
        _orchestrator(tmp_path, FixedModel(0.5), FixedReviewer()).decide(_request())
    )

    assert result.review_invoked is True
    assert all(result.prompt_components.values())
    assert calls == 1


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (UpstreamAction.ALLOW, FinalDecision.ALLOW),
        (UpstreamAction.BLOCK, FinalDecision.BLOCK),
    ],
)
def test_post_route_terminal_action_skips_state_and_llm(tmp_path, action, expected) -> None:
    class UnexpectedStore:
        async def load(self, request):
            raise AssertionError("terminal upstream actions must not load evidence")

        async def close(self):
            return None

    model = FixedModel(0.99)
    reviewer = FixedReviewer()
    result = asyncio.run(
        _orchestrator(
            tmp_path, model, reviewer, evidence_store=UnexpectedStore()
        ).decide_post_route(_post_route_request(action))
    )

    assert result.framework == DecisionFramework.POST_ROUTE_AGENT
    assert result.decision == expected
    assert result.evidence_source == "not_read"
    assert result.latency.external_upstream_ms == 7.5
    assert result.latency.combined_total_ms is not None
    assert model.calls == 0
    assert reviewer.calls == 0


def test_post_route_review_retrieves_context_once_and_does_not_rerun_model(
    tmp_path, monkeypatch
) -> None:
    class CountingStore(InMemoryEvidenceStore):
        def __init__(self, events):
            super().__init__(events)
            self.calls = 0

        async def load(self, request):
            self.calls += 1
            return await super().load(request)

    prepare_calls = 0
    original = orchestrator_module.prepare_online_evidence

    def counted_prepare(*args, **kwargs):
        nonlocal prepare_calls
        prepare_calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(orchestrator_module, "prepare_online_evidence", counted_prepare)
    base = _request()
    store = CountingStore(base.related_history)
    model = FixedModel(0.99)
    reviewer = FixedReviewer(risk_level=5)
    result = asyncio.run(
        _orchestrator(
            tmp_path, model, reviewer, evidence_store=store
        ).decide_post_route(_post_route_request(UpstreamAction.REVIEW))
    )

    assert result.framework == DecisionFramework.POST_ROUTE_AGENT
    assert result.decision == FinalDecision.BLOCK
    assert result.source == DecisionSource.LLM_REVIEW
    assert result.history_events == 1
    assert result.upstream_model_version == "upstream-model-v1"
    assert result.upstream_policy_version == "upstream-router-v1"
    assert store.calls == 1
    assert prepare_calls == 1
    assert model.calls == 0
    assert reviewer.calls == 1


def test_post_route_review_failure_preserves_upstream_allow(tmp_path) -> None:
    result = asyncio.run(
        _orchestrator(
            tmp_path,
            FixedModel(0.99),
            FixedReviewer(failure=True),
            evidence_store=InMemoryEvidenceStore(),
        ).decide_post_route(_post_route_request(UpstreamAction.REVIEW))
    )

    assert result.decision == FinalDecision.ALLOW
    assert result.source == DecisionSource.FALLBACK
    assert result.fallback_reason == "timeout"


def test_upstream_route_emulator_returns_review_without_calling_llm(tmp_path) -> None:
    model = FixedModel(0.5)
    reviewer = FixedReviewer()
    result = asyncio.run(
        _orchestrator(tmp_path, model, reviewer).route_upstream(_request())
    )

    assert result.upstream_action == UpstreamAction.REVIEW
    assert result.route_reason == "score_band_review"
    assert result.upstream_model_version == "test-model"
    assert result.upstream_policy_version == "test-policy"
    assert model.calls == 1
    assert reviewer.calls == 0


def test_upstream_route_emulator_preserves_rule_block(tmp_path) -> None:
    model = FixedModel(0.5)
    reviewer = FixedReviewer()
    result = asyncio.run(
        _orchestrator(tmp_path, model, reviewer, hard_limit=50).route_upstream(
            _request(100)
        )
    )

    assert result.upstream_action == UpstreamAction.BLOCK
    assert result.route_reason == "rule_block"
    assert result.upstream_score is None
    assert model.calls == 0
    assert reviewer.calls == 0

