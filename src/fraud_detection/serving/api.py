from __future__ import annotations

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from fraud_detection.serving.bootstrap import build_orchestrator
from fraud_detection.serving.metrics import observe, observe_upstream_route
from fraud_detection.serving.orchestrator import FraudDecisionOrchestrator
from fraud_detection.serving.schemas import (
    BatchPostRouteDecisionRequest,
    BatchRiskDecisionRequest,
    BatchRiskDecisionResponse,
    PostRouteDecisionRequest,
    RiskDecisionRequest,
    RiskDecisionResponse,
    UpstreamRouteResponse,
)

logger = logging.getLogger("fraud-risk-service")


def create_app(
    injected_orchestrator: FraudDecisionOrchestrator | None = None,
) -> FastAPI:
    state: dict[str, Any] = {"orchestrator": injected_orchestrator}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if state["orchestrator"] is None:
            config_path = os.environ.get("FRAUD_SERVICE_CONFIG", "configs/production.yaml")
            state["orchestrator"] = build_orchestrator(config_path)
        yield
        orchestrator = state.get("orchestrator")
        if orchestrator is not None:
            await orchestrator.close()

    app = FastAPI(
        title="Coinbase-aligned Fraud Risk Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready")
    async def ready() -> dict[str, str]:
        orchestrator = state.get("orchestrator")
        if orchestrator is None or not await orchestrator.ready():
            raise HTTPException(status_code=503, detail="orchestrator_not_ready")
        return {"status": "ready"}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/risk/decide", response_model=RiskDecisionResponse)
    async def decide(request: RiskDecisionRequest) -> RiskDecisionResponse:
        orchestrator: FraudDecisionOrchestrator = state["orchestrator"]
        try:
            result = await orchestrator.decide(request)
        except Exception as exc:
            logger.exception("risk_decision_failed", extra={"request_id": request.request_id})
            raise HTTPException(status_code=500, detail="risk_decision_failed") from exc
        observe(result)
        _audit(result)
        return result

    @app.post("/v1/risk/decide-batch", response_model=BatchRiskDecisionResponse)
    async def decide_batch(request: BatchRiskDecisionRequest) -> BatchRiskDecisionResponse:
        orchestrator: FraudDecisionOrchestrator = state["orchestrator"]
        result = await orchestrator.decide_batch(request.requests)
        for item in result.results:
            if item is not None:
                observe(item)
                _audit(item)
        return result

    @app.post("/v1/risk/upstream/route", response_model=UpstreamRouteResponse)
    async def route_upstream(request: RiskDecisionRequest) -> UpstreamRouteResponse:
        orchestrator: FraudDecisionOrchestrator = state["orchestrator"]
        try:
            result = await orchestrator.route_upstream(request)
        except Exception as exc:
            logger.exception("upstream_route_failed", extra={"request_id": request.request_id})
            raise HTTPException(status_code=500, detail="upstream_route_failed") from exc
        observe_upstream_route(result)
        logger.info("upstream_route", extra={"audit": json.loads(result.model_dump_json())})
        return result

    @app.post("/v1/risk/post-route/decide", response_model=RiskDecisionResponse)
    async def decide_post_route(
        request: PostRouteDecisionRequest,
    ) -> RiskDecisionResponse:
        orchestrator: FraudDecisionOrchestrator = state["orchestrator"]
        try:
            result = await orchestrator.decide_post_route(request)
        except Exception as exc:
            logger.exception(
                "post_route_decision_failed", extra={"request_id": request.request_id}
            )
            raise HTTPException(status_code=500, detail="post_route_decision_failed") from exc
        observe(result)
        _audit(result)
        return result

    @app.post(
        "/v1/risk/post-route/decide-batch",
        response_model=BatchRiskDecisionResponse,
    )
    async def decide_post_route_batch(
        request: BatchPostRouteDecisionRequest,
    ) -> BatchRiskDecisionResponse:
        orchestrator: FraudDecisionOrchestrator = state["orchestrator"]
        result = await orchestrator.decide_post_route_batch(request.requests)
        for item in result.results:
            if item is not None:
                observe(item)
                _audit(item)
        return result

    return app


def _audit(response: RiskDecisionResponse) -> None:
    # Do not log prompts or full transaction payloads. The transaction ID should be a safe internal
    # pseudonymous identifier before reaching this boundary.
    logger.info("risk_decision", extra={"audit": json.loads(response.model_dump_json())})


app = create_app()

