from __future__ import annotations

from prometheus_client import Counter, Histogram

from fraud_detection.serving.schemas import RiskDecisionResponse, UpstreamRouteResponse

REQUESTS = Counter(
    "fraud_risk_requests_total",
    "Risk-decision requests",
    ["framework", "decision", "source", "review_invoked"],
)
FALLBACKS = Counter(
    "fraud_risk_fallbacks_total",
    "LLM-review fallback events",
    ["framework", "reason"],
)
TOTAL_LATENCY = Histogram(
    "fraud_risk_total_latency_seconds",
    "End-to-end risk decision latency",
    ["framework"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 5.0),
)
STATE_READ_LATENCY = Histogram(
    "fraud_risk_state_read_latency_seconds",
    "Online evidence-store read latency",
    ["framework"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
EVIDENCE_PREPARE_LATENCY = Histogram(
    "fraud_risk_evidence_prepare_latency_seconds",
    "Point-in-time evidence preparation latency",
    ["framework"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
)
PROMPT_BUILD_LATENCY = Histogram(
    "fraud_risk_prompt_build_latency_seconds",
    "LLM prompt construction latency",
    ["framework"],
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
)
RULES_LATENCY = Histogram(
    "fraud_risk_rules_latency_seconds",
    "Deterministic rules latency",
    ["framework"],
    buckets=(0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025),
)
ROUTING_LATENCY = Histogram(
    "fraud_risk_routing_latency_seconds",
    "Deterministic routing-policy latency",
    ["framework"],
    buckets=(0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01),
)
RESPONSE_POLICY_LATENCY = Histogram(
    "fraud_risk_response_policy_latency_seconds",
    "Risk-level-to-decision policy latency",
    ["framework"],
    buckets=(0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01),
)
TRADITIONAL_LATENCY = Histogram(
    "fraud_risk_traditional_model_latency_seconds",
    "Traditional-model prediction latency",
    ["framework"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
LLM_LATENCY = Histogram(
    "fraud_risk_llm_latency_seconds",
    "LLM review latency",
    ["framework"],
    buckets=(0.1, 0.25, 0.5, 0.75, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0),
)
UPSTREAM_ROUTES = Counter(
    "fraud_upstream_routes_total",
    "Framework B upstream routing outcomes",
    ["action", "reason"],
)
UPSTREAM_ROUTE_LATENCY = Histogram(
    "fraud_upstream_route_latency_seconds",
    "Framework B upstream rules/model/router emulator latency",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)


def observe(response: RiskDecisionResponse) -> None:
    framework = response.framework.value
    REQUESTS.labels(
        framework=framework,
        decision=response.decision.value,
        source=response.source.value,
        review_invoked=str(response.review_invoked).lower(),
    ).inc()
    TOTAL_LATENCY.labels(framework=framework).observe(response.latency.total_ms / 1000)
    STATE_READ_LATENCY.labels(framework=framework).observe(
        response.latency.state_read_ms / 1000
    )
    EVIDENCE_PREPARE_LATENCY.labels(framework=framework).observe(
        response.latency.evidence_prepare_ms / 1000
    )
    RULES_LATENCY.labels(framework=framework).observe(response.latency.rules_ms / 1000)
    ROUTING_LATENCY.labels(framework=framework).observe(
        response.latency.routing_ms / 1000
    )
    PROMPT_BUILD_LATENCY.labels(framework=framework).observe(
        response.latency.prompt_build_ms / 1000
    )
    RESPONSE_POLICY_LATENCY.labels(framework=framework).observe(
        response.latency.response_policy_ms / 1000
    )
    TRADITIONAL_LATENCY.labels(framework=framework).observe(
        response.latency.traditional_model_ms / 1000
    )
    if response.review_invoked:
        LLM_LATENCY.labels(framework=framework).observe(response.latency.llm_ms / 1000)
    if response.fallback_reason:
        FALLBACKS.labels(
            framework=framework, reason=response.fallback_reason
        ).inc()


def observe_upstream_route(response: UpstreamRouteResponse) -> None:
    UPSTREAM_ROUTES.labels(
        action=response.upstream_action.value, reason=response.route_reason
    ).inc()
    UPSTREAM_ROUTE_LATENCY.observe(response.latency.total_ms / 1000)

