from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

from fraud_detection.serving.features import prepare_online_evidence
from fraud_detection.serving.prompt import FraudPromptBuilder, PromptComponents
from fraud_detection.serving.schemas import RiskDecisionRequest, TransactionEvent
from fraud_detection.serving.state import InMemoryEvidenceStore, RedisEvidenceStore


def _event(
    transaction_id: str,
    event_time: datetime,
    *,
    customer_id: str = "customer-a",
    terminal_id: str = "terminal-a",
) -> TransactionEvent:
    return TransactionEvent(
        transaction_id=transaction_id,
        event_time=event_time,
        customer_id=customer_id,
        terminal_id=terminal_id,
        amount=10,
        merchant_category="grocery",
        channel="web",
        country="US",
    )


def _request(current: TransactionEvent) -> RiskDecisionRequest:
    return RiskDecisionRequest(request_id="request", current_transaction=current)


def test_in_memory_store_returns_only_strict_prior_related_events() -> None:
    now = datetime(2026, 1, 2, tzinfo=UTC)
    current = _event("current", now)
    customer_prior = _event("customer-prior", now - timedelta(minutes=2), terminal_id="other")
    terminal_prior = _event("terminal-prior", now - timedelta(minutes=1), customer_id="other")
    unrelated = _event(
        "unrelated",
        now - timedelta(minutes=1),
        customer_id="other",
        terminal_id="other",
    )
    future = _event("future", now + timedelta(seconds=1))
    store = InMemoryEvidenceStore([future, unrelated, terminal_prior, customer_prior])

    snapshot = asyncio.run(store.load(_request(current)))

    assert [event.transaction_id for event in snapshot.events] == [
        "customer-prior",
        "terminal-prior",
    ]
    assert snapshot.source == "memory"


def test_redis_store_deduplicates_customer_and_terminal_results() -> None:
    now = datetime(2026, 1, 2, tzinfo=UTC)
    current = _event("current", now)
    prior = _event("prior", now - timedelta(minutes=1))

    class FakePipeline:
        def __init__(self) -> None:
            self.reads = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        def zrevrangebyscore(self, *args, **kwargs):
            self.reads += 1
            return self

        async def execute(self):
            assert self.reads == 2
            encoded = prior.model_dump_json()
            return [[encoded], [encoded]]

    class FakeRedis:
        def pipeline(self, *, transaction):
            assert transaction is False
            return FakePipeline()

    store = RedisEvidenceStore(FakeRedis())
    snapshot = asyncio.run(store.load(_request(current)))

    assert [event.transaction_id for event in snapshot.events] == ["prior"]
    assert snapshot.source == "redis"


def test_prompt_excludes_other_customers_terminal_history(tmp_path) -> None:
    now = datetime(2026, 1, 2, tzinfo=UTC)
    current = _event("current", now)
    own_prior = _event("own-prior", now - timedelta(minutes=2), terminal_id="other")
    terminal_prior = _event("terminal-prior", now - timedelta(minutes=1), customer_id="other")
    evidence = prepare_online_evidence(
        current,
        [terminal_prior, own_prior],
        evidence_source="test",
    )
    guidance = tmp_path / "guidance.md"
    examples = tmp_path / "examples.json"
    guidance.write_text("Use supplied evidence.", encoding="utf-8")
    examples.write_text("[]", encoding="utf-8")
    prompt = FraudPromptBuilder(
        guidance,
        examples,
        prompt_version="test-v1",
    ).build_prepared(evidence)
    rendered = json.dumps(prompt.messages)

    assert "own-prior" in rendered
    assert "terminal-prior" not in rendered


def test_prompt_components_make_the_five_inputs_explicit(tmp_path) -> None:
    now = datetime(2026, 1, 2, tzinfo=UTC)
    current = _event("current", now)
    prior = _event("prior", now - timedelta(minutes=2))
    evidence = prepare_online_evidence(current, [prior], evidence_source="test")
    guidance = tmp_path / "guidance.md"
    examples = tmp_path / "examples.json"
    guidance.write_text("GUIDANCE_SENTINEL", encoding="utf-8")
    examples.write_text(
        json.dumps(
            [
                {
                    "input": {"current_transaction": {"transaction_id": "example"}},
                    "output": "RISK_LEVEL: 1",
                }
            ]
        ),
        encoding="utf-8",
    )

    full = FraudPromptBuilder(
        guidance,
        examples,
        prompt_version="full",
    ).build_prepared(evidence)
    full_rendered = json.dumps(full.messages)
    assert all(full.components.values())
    assert "current" in full_rendered
    assert "prior" in full_rendered
    assert "historical_summary" in full_rendered
    assert "GUIDANCE_SENTINEL" in full_rendered
    assert "example" in full_rendered

    current_only = FraudPromptBuilder(
        guidance,
        examples,
        prompt_version="current-only",
        components=PromptComponents(
            include_history=False,
            include_historical_summary=False,
            include_guidance=False,
            include_calibration_examples=False,
        ),
    ).build_prepared(evidence)
    current_rendered = json.dumps(current_only.messages)
    assert current_only.components["current_transaction"] is True
    assert sum(current_only.components.values()) == 1
    assert "current" in current_rendered
    assert "prior" not in current_rendered
    assert "historical_summary" not in current_rendered
    assert "GUIDANCE_SENTINEL" not in current_rendered
    assert "example" not in current_rendered
