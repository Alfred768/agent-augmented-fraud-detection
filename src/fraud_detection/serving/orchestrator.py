from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from fraud_detection.serving.features import prepare_online_evidence
from fraud_detection.serving.llm import LLMReviewFailure, OpenAICompatibleReviewer
from fraud_detection.serving.model import TraditionalRiskModel
from fraud_detection.serving.prompt import FraudPromptBuilder
from fraud_detection.serving.rules import RuleEngine
from fraud_detection.serving.schemas import (
    BatchRiskDecisionResponse,
    DecisionFramework,
    DecisionSource,
    FinalDecision,
    PostRouteDecisionRequest,
    RiskDecisionRequest,
    RiskDecisionResponse,
    StageLatency,
    UpstreamAction,
    UpstreamRouteResponse,
)
from fraud_detection.serving.state import EvidenceStore, EvidenceStoreError


@dataclass(frozen=True)
class DecisionPolicy:
    policy_version: str
    upstream_block_threshold: float
    review_score_lower: float
    review_score_upper: float
    review_risk_level_threshold: int
    review_burst_count_1h: int
    review_high_amount: float
    evidence_failure_action: FinalDecision


class FraudDecisionOrchestrator:
    def __init__(
        self,
        model: TraditionalRiskModel,
        rules: RuleEngine,
        reviewer: OpenAICompatibleReviewer,
        prompt_builder: FraudPromptBuilder,
        policy: DecisionPolicy,
        evidence_store: EvidenceStore,
    ) -> None:
        self.model = model
        self.rules = rules
        self.reviewer = reviewer
        self.prompt_builder = prompt_builder
        self.policy = policy
        self.evidence_store = evidence_store

    async def ready(self) -> bool:
        return await self.evidence_store.ready()

    async def close(self) -> None:
        await asyncio.gather(
            self.reviewer.close(),
            self.evidence_store.close(),
            return_exceptions=True,
        )

    async def decide(self, request: RiskDecisionRequest) -> RiskDecisionResponse:
        total_started = time.perf_counter()

        state_started = time.perf_counter()
        try:
            snapshot = await self.evidence_store.load(request)
        except EvidenceStoreError as exc:
            state_read_ms = _elapsed_ms(state_started)
            return self._response(
                request=request,
                decision=self.policy.evidence_failure_action,
                source=DecisionSource.FALLBACK,
                review_invoked=False,
                score=None,
                rule_hits=[],
                total_started=total_started,
                state_read_ms=state_read_ms,
                fallback_reason=str(exc),
                evidence_source="unavailable",
                evidence_version=None,
                history_events=0,
            )
        state_read_ms = _elapsed_ms(state_started)

        prepare_started = time.perf_counter()
        evidence = prepare_online_evidence(
            request.current_transaction,
            snapshot.events,
            evidence_source=snapshot.source,
            evidence_version=snapshot.version,
        )
        evidence_prepare_ms = _elapsed_ms(prepare_started)

        rules_started = time.perf_counter()
        rule_result = self.rules.evaluate_prepared(evidence)
        rules_ms = _elapsed_ms(rules_started)
        if rule_result.block:
            return self._response(
                request=request,
                decision=FinalDecision.BLOCK,
                source=DecisionSource.RULE,
                review_invoked=False,
                score=None,
                rule_hits=list(rule_result.hits),
                total_started=total_started,
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
                evidence_source=evidence.evidence_source,
                evidence_version=evidence.evidence_version,
                history_events=len(evidence.customer_history),
            )

        model_started = time.perf_counter()
        score = self.model.predict_score(evidence.features)
        model_ms = _elapsed_ms(model_started)

        routing_started = time.perf_counter()
        if score >= self.policy.upstream_block_threshold:
            routing_ms = _elapsed_ms(routing_started)
            return self._response(
                request=request,
                decision=FinalDecision.BLOCK,
                source=DecisionSource.TRADITIONAL_MODEL,
                review_invoked=False,
                score=score,
                rule_hits=[],
                total_started=total_started,
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
                model_ms=model_ms,
                routing_ms=routing_ms,
                evidence_source=evidence.evidence_source,
                evidence_version=evidence.evidence_version,
                history_events=len(evidence.customer_history),
            )

        behavioral_trigger = (
            float(evidence.features.iloc[0]["customer_prior_count_1h"])
            >= self.policy.review_burst_count_1h
            or request.current_transaction.amount >= self.policy.review_high_amount
        )
        should_review = (
            self.policy.review_score_lower <= score < self.policy.review_score_upper
            or behavioral_trigger
        )
        routing_ms = _elapsed_ms(routing_started)
        if not should_review:
            return self._response(
                request=request,
                decision=FinalDecision.ALLOW,
                source=DecisionSource.UPSTREAM_ALLOW,
                review_invoked=False,
                score=score,
                rule_hits=[],
                total_started=total_started,
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
                model_ms=model_ms,
                routing_ms=routing_ms,
                evidence_source=evidence.evidence_source,
                evidence_version=evidence.evidence_version,
                history_events=len(evidence.customer_history),
            )

        prompt_started = time.perf_counter()
        prompt = self.prompt_builder.build_prepared(
            evidence,
            upstream_context={
                "upstream_score": score,
                "upstream_action": UpstreamAction.REVIEW.value,
            },
        )
        prompt_build_ms = _elapsed_ms(prompt_started)
        try:
            review = await self.reviewer.review(prompt)
        except LLMReviewFailure as exc:
            # Fall back to the already-approved upstream decision. A stricter fallback is a
            # separate policy variant and must be validated before deployment.
            return self._response(
                request=request,
                decision=FinalDecision.ALLOW,
                source=DecisionSource.FALLBACK,
                review_invoked=True,
                score=score,
                rule_hits=[],
                total_started=total_started,
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
                model_ms=model_ms,
                routing_ms=routing_ms,
                prompt_build_ms=prompt_build_ms,
                llm_ms=exc.elapsed_ms,
                retries=max(0, exc.attempts - 1),
                fallback_reason=exc.reason,
                prompt_version=prompt.prompt_version,
                prompt_components=prompt.components,
                evidence_source=evidence.evidence_source,
                evidence_version=evidence.evidence_version,
                history_events=len(evidence.customer_history),
            )

        policy_started = time.perf_counter()
        decision = (
            FinalDecision.BLOCK
            if review.risk_level >= self.policy.review_risk_level_threshold
            else FinalDecision.ALLOW
        )
        response_policy_ms = _elapsed_ms(policy_started)
        return self._response(
            request=request,
            decision=decision,
            source=DecisionSource.LLM_REVIEW,
            review_invoked=True,
            score=score,
            rule_hits=[],
            total_started=total_started,
            state_read_ms=state_read_ms,
            evidence_prepare_ms=evidence_prepare_ms,
            rules_ms=rules_ms,
            model_ms=model_ms,
            routing_ms=routing_ms,
            prompt_build_ms=prompt_build_ms,
            llm_ms=review.elapsed_ms,
            response_policy_ms=response_policy_ms,
            risk_level=review.risk_level,
            model_used=review.model_used,
            prompt_version=prompt.prompt_version,
            prompt_components=prompt.components,
            retries=review.retries,
            prompt_tokens=review.prompt_tokens,
            completion_tokens=review.completion_tokens,
            evidence_source=evidence.evidence_source,
            evidence_version=evidence.evidence_version,
            history_events=len(evidence.customer_history),
        )

    async def decide_batch(
        self, requests: list[RiskDecisionRequest]
    ) -> BatchRiskDecisionResponse:
        outcomes = await asyncio.gather(
            *(self.decide(request) for request in requests), return_exceptions=True
        )
        results: list[RiskDecisionResponse | None] = []
        errors: list[str | None] = []
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                results.append(None)
                errors.append(type(outcome).__name__)
            else:
                results.append(outcome)
                errors.append(None)
        return BatchRiskDecisionResponse(results=results, errors=errors)

    async def route_upstream(self, request: RiskDecisionRequest) -> UpstreamRouteResponse:
        """Run the existing rules/model/router without invoking the agent harness."""
        total_started = time.perf_counter()
        state_started = time.perf_counter()
        try:
            snapshot = await self.evidence_store.load(request)
        except EvidenceStoreError as exc:
            return self._route_response(
                request=request,
                action=UpstreamAction(self.policy.evidence_failure_action.value),
                score=None,
                rule_hits=[],
                route_reason="evidence_failure",
                evidence_source="unavailable",
                evidence_version=None,
                history_events=0,
                total_started=total_started,
                state_read_ms=_elapsed_ms(state_started),
                fallback_reason=str(exc),
            )
        state_read_ms = _elapsed_ms(state_started)

        prepare_started = time.perf_counter()
        evidence = prepare_online_evidence(
            request.current_transaction,
            snapshot.events,
            evidence_source=snapshot.source,
            evidence_version=snapshot.version,
        )
        evidence_prepare_ms = _elapsed_ms(prepare_started)

        rules_started = time.perf_counter()
        rule_result = self.rules.evaluate_prepared(evidence)
        rules_ms = _elapsed_ms(rules_started)
        if rule_result.block:
            return self._route_response(
                request=request,
                action=UpstreamAction.BLOCK,
                score=None,
                rule_hits=list(rule_result.hits),
                route_reason="rule_block",
                evidence_source=evidence.evidence_source,
                evidence_version=evidence.evidence_version,
                history_events=len(evidence.customer_history),
                total_started=total_started,
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
            )

        model_started = time.perf_counter()
        score = self.model.predict_score(evidence.features)
        model_ms = _elapsed_ms(model_started)
        routing_started = time.perf_counter()
        if score >= self.policy.upstream_block_threshold:
            action = UpstreamAction.BLOCK
            route_reason = "model_block"
        else:
            behavioral_trigger = (
                float(evidence.features.iloc[0]["customer_prior_count_1h"])
                >= self.policy.review_burst_count_1h
                or request.current_transaction.amount >= self.policy.review_high_amount
            )
            score_band = self.policy.review_score_lower <= score < self.policy.review_score_upper
            action = UpstreamAction.REVIEW if score_band or behavioral_trigger else UpstreamAction.ALLOW
            route_reason = (
                "score_band_review"
                if score_band
                else "behavioral_review"
                if behavioral_trigger
                else "low_risk_allow"
            )
        routing_ms = _elapsed_ms(routing_started)
        return self._route_response(
            request=request,
            action=action,
            score=score,
            rule_hits=[],
            route_reason=route_reason,
            evidence_source=evidence.evidence_source,
            evidence_version=evidence.evidence_version,
            history_events=len(evidence.customer_history),
            total_started=total_started,
            state_read_ms=state_read_ms,
            evidence_prepare_ms=evidence_prepare_ms,
            rules_ms=rules_ms,
            model_ms=model_ms,
            routing_ms=routing_ms,
        )

    async def decide_post_route(
        self, request: PostRouteDecisionRequest
    ) -> RiskDecisionResponse:
        """Execute only the post-routing agent harness.

        Rules, traditional-model inference, and allow/review/block routing have already
        happened in the caller. Only ``review`` requests retrieve context and invoke the LLM.
        This makes the latency and ownership boundary materially different from ``decide``.
        """
        total_started = time.perf_counter()
        response_kwargs = {
            "request": request,
            "framework": DecisionFramework.POST_ROUTE_AGENT,
            "score": request.upstream_score,
            "rule_hits": request.upstream_rule_hits,
            "total_started": total_started,
            "upstream_model_version": request.upstream_model_version,
            "upstream_policy_version": request.upstream_policy_version,
            "external_upstream_ms": request.upstream_latency_ms,
        }

        if request.upstream_action == UpstreamAction.BLOCK:
            return self._response(
                **response_kwargs,
                decision=FinalDecision.BLOCK,
                source=DecisionSource.UPSTREAM_BLOCK,
                review_invoked=False,
                evidence_source="not_read",
                evidence_version=None,
                history_events=0,
            )
        if request.upstream_action == UpstreamAction.ALLOW:
            return self._response(
                **response_kwargs,
                decision=FinalDecision.ALLOW,
                source=DecisionSource.UPSTREAM_ALLOW,
                review_invoked=False,
                evidence_source="not_read",
                evidence_version=None,
                history_events=0,
            )

        state_started = time.perf_counter()
        try:
            snapshot = await self.evidence_store.load(request)
        except EvidenceStoreError as exc:
            return self._response(
                **response_kwargs,
                decision=self.policy.evidence_failure_action,
                source=DecisionSource.FALLBACK,
                review_invoked=False,
                state_read_ms=_elapsed_ms(state_started),
                fallback_reason=str(exc),
                evidence_source="unavailable",
                evidence_version=None,
                history_events=0,
            )
        state_read_ms = _elapsed_ms(state_started)

        prepare_started = time.perf_counter()
        evidence = prepare_online_evidence(
            request.current_transaction,
            snapshot.events,
            evidence_source=snapshot.source,
            evidence_version=snapshot.version,
        )
        evidence_prepare_ms = _elapsed_ms(prepare_started)

        prompt_started = time.perf_counter()
        prompt = self.prompt_builder.build_prepared(
            evidence,
            upstream_context={
                "upstream_score": request.upstream_score,
                "upstream_action": request.upstream_action.value,
            },
        )
        prompt_build_ms = _elapsed_ms(prompt_started)
        try:
            review = await self.reviewer.review(prompt)
        except LLMReviewFailure as exc:
            return self._response(
                **response_kwargs,
                decision=FinalDecision.ALLOW,
                source=DecisionSource.FALLBACK,
                review_invoked=True,
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                prompt_build_ms=prompt_build_ms,
                llm_ms=exc.elapsed_ms,
                retries=max(0, exc.attempts - 1),
                fallback_reason=exc.reason,
                prompt_version=prompt.prompt_version,
                prompt_components=prompt.components,
                evidence_source=evidence.evidence_source,
                evidence_version=evidence.evidence_version,
                history_events=len(evidence.customer_history),
            )

        policy_started = time.perf_counter()
        decision = (
            FinalDecision.BLOCK
            if review.risk_level >= self.policy.review_risk_level_threshold
            else FinalDecision.ALLOW
        )
        response_policy_ms = _elapsed_ms(policy_started)
        return self._response(
            **response_kwargs,
            decision=decision,
            source=DecisionSource.LLM_REVIEW,
            review_invoked=True,
            state_read_ms=state_read_ms,
            evidence_prepare_ms=evidence_prepare_ms,
            prompt_build_ms=prompt_build_ms,
            llm_ms=review.elapsed_ms,
            response_policy_ms=response_policy_ms,
            risk_level=review.risk_level,
            model_used=review.model_used,
            prompt_version=prompt.prompt_version,
            prompt_components=prompt.components,
            retries=review.retries,
            prompt_tokens=review.prompt_tokens,
            completion_tokens=review.completion_tokens,
            evidence_source=evidence.evidence_source,
            evidence_version=evidence.evidence_version,
            history_events=len(evidence.customer_history),
        )

    async def decide_post_route_batch(
        self, requests: list[PostRouteDecisionRequest]
    ) -> BatchRiskDecisionResponse:
        outcomes = await asyncio.gather(
            *(self.decide_post_route(request) for request in requests),
            return_exceptions=True,
        )
        results: list[RiskDecisionResponse | None] = []
        errors: list[str | None] = []
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                results.append(None)
                errors.append(type(outcome).__name__)
            else:
                results.append(outcome)
                errors.append(None)
        return BatchRiskDecisionResponse(results=results, errors=errors)

    def _route_response(
        self,
        *,
        request: RiskDecisionRequest,
        action: UpstreamAction,
        score: float | None,
        rule_hits: list[str],
        route_reason: str,
        evidence_source: str,
        evidence_version: str | None,
        history_events: int,
        total_started: float,
        state_read_ms: float = 0.0,
        evidence_prepare_ms: float = 0.0,
        rules_ms: float = 0.0,
        model_ms: float = 0.0,
        routing_ms: float = 0.0,
        fallback_reason: str | None = None,
    ) -> UpstreamRouteResponse:
        return UpstreamRouteResponse(
            request_id=request.request_id,
            transaction_id=request.current_transaction.transaction_id,
            upstream_action=action,
            upstream_score=score,
            upstream_rule_hits=rule_hits,
            upstream_model_version=self.model.model_version,
            upstream_policy_version=self.policy.policy_version,
            route_reason=route_reason,
            evidence_source=evidence_source,
            evidence_version=evidence_version,
            history_events=history_events,
            fallback_reason=fallback_reason,
            latency=StageLatency(
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
                traditional_model_ms=model_ms,
                routing_ms=routing_ms,
                total_ms=_elapsed_ms(total_started),
            ),
        )

    def _response(
        self,
        *,
        request: RiskDecisionRequest | PostRouteDecisionRequest,
        decision: FinalDecision,
        source: DecisionSource,
        review_invoked: bool,
        score: float | None,
        rule_hits: list[str],
        total_started: float,
        evidence_source: str,
        evidence_version: str | None,
        history_events: int,
        framework: DecisionFramework = DecisionFramework.INTEGRATED_STATE_FIRST,
        upstream_model_version: str | None = None,
        upstream_policy_version: str | None = None,
        external_upstream_ms: float | None = None,
        state_read_ms: float = 0.0,
        evidence_prepare_ms: float = 0.0,
        rules_ms: float = 0.0,
        model_ms: float = 0.0,
        routing_ms: float = 0.0,
        prompt_build_ms: float = 0.0,
        llm_ms: float = 0.0,
        response_policy_ms: float = 0.0,
        risk_level: int | None = None,
        model_used: str | None = None,
        prompt_version: str | None = None,
        prompt_components: dict[str, bool] | None = None,
        retries: int = 0,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        fallback_reason: str | None = None,
    ) -> RiskDecisionResponse:
        total_ms = _elapsed_ms(total_started)
        return RiskDecisionResponse(
            request_id=request.request_id,
            transaction_id=request.current_transaction.transaction_id,
            framework=framework,
            decision=decision,
            source=source,
            review_invoked=review_invoked,
            upstream_score=None if score is None else min(1.0, max(0.0, score)),
            rule_hits=rule_hits,
            risk_level=risk_level,
            model_used=model_used,
            prompt_version=prompt_version,
            prompt_components=prompt_components or {},
            policy_version=self.policy.policy_version,
            upstream_model_version=upstream_model_version,
            upstream_policy_version=upstream_policy_version,
            evidence_source=evidence_source,
            evidence_version=evidence_version,
            history_events=history_events,
            retries=retries,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            fallback_reason=fallback_reason,
            latency=StageLatency(
                state_read_ms=state_read_ms,
                evidence_prepare_ms=evidence_prepare_ms,
                rules_ms=rules_ms,
                traditional_model_ms=model_ms,
                routing_ms=routing_ms,
                prompt_build_ms=prompt_build_ms,
                llm_ms=llm_ms,
                response_policy_ms=response_policy_ms,
                external_upstream_ms=external_upstream_ms,
                total_ms=total_ms,
                combined_total_ms=(
                    None
                    if external_upstream_ms is None
                    else external_upstream_ms + total_ms
                ),
            ),
        )


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
