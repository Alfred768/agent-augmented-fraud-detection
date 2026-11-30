from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from ray import serve

from fraud_detection.serving.bootstrap import build_orchestrator
from fraud_detection.serving.metrics import observe, observe_upstream_route
from fraud_detection.serving.schemas import (
    BatchPostRouteDecisionRequest,
    BatchRiskDecisionRequest,
    BatchRiskDecisionResponse,
    PostRouteDecisionRequest,
    RiskDecisionRequest,
    RiskDecisionResponse,
    UpstreamRouteResponse,
)

http_app = FastAPI(title="Fraud Risk Orchestrator")


@serve.deployment(
    max_ongoing_requests=128,
    autoscaling_config={
        "min_replicas": 2,
        "max_replicas": 20,
        "target_ongoing_requests": 32,
    },
    health_check_period_s=10,
    health_check_timeout_s=5,
    graceful_shutdown_timeout_s=30,
)
@serve.ingress(http_app)
class FraudRiskIngress:
    def __init__(self) -> None:
        self.orchestrator = build_orchestrator(
            os.environ.get("FRAUD_SERVICE_CONFIG", "configs/production.yaml")
        )

    @http_app.get("/health/live")
    async def live(self) -> dict[str, str]:
        return {"status": "live"}

    @http_app.get("/health/ready")
    async def ready(self) -> dict[str, str]:
        if not await self.orchestrator.ready():
            raise HTTPException(status_code=503, detail="evidence_store_not_ready")
        return {"status": "ready"}

    @http_app.get("/metrics")
    async def metrics(self) -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @http_app.post("/v1/risk/decide", response_model=RiskDecisionResponse)
    async def decide(self, request: RiskDecisionRequest) -> RiskDecisionResponse:
        try:
            result = await self.orchestrator.decide(request)
        except Exception as exc:
            raise HTTPException(status_code=500, detail="risk_decision_failed") from exc
        observe(result)
        return result

    @http_app.post("/v1/risk/decide-batch", response_model=BatchRiskDecisionResponse)
    async def decide_batch(
        self, request: BatchRiskDecisionRequest
    ) -> BatchRiskDecisionResponse:
        result = await self.orchestrator.decide_batch(request.requests)
        for item in result.results:
            if item is not None:
                observe(item)
        return result

    @http_app.post("/v1/risk/upstream/route", response_model=UpstreamRouteResponse)
    async def route_upstream(
        self, request: RiskDecisionRequest
    ) -> UpstreamRouteResponse:
        try:
            result = await self.orchestrator.route_upstream(request)
        except Exception as exc:
            raise HTTPException(status_code=500, detail="upstream_route_failed") from exc
        observe_upstream_route(result)
        return result

    @http_app.post("/v1/risk/post-route/decide", response_model=RiskDecisionResponse)
    async def decide_post_route(
        self, request: PostRouteDecisionRequest
    ) -> RiskDecisionResponse:
        try:
            result = await self.orchestrator.decide_post_route(request)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="post_route_decision_failed"
            ) from exc
        observe(result)
        return result

    @http_app.post(
        "/v1/risk/post-route/decide-batch",
        response_model=BatchRiskDecisionResponse,
    )
    async def decide_post_route_batch(
        self, request: BatchPostRouteDecisionRequest
    ) -> BatchRiskDecisionResponse:
        result = await self.orchestrator.decide_post_route_batch(request.requests)
        for item in result.results:
            if item is not None:
                observe(item)
        return result


app = FraudRiskIngress.bind()

