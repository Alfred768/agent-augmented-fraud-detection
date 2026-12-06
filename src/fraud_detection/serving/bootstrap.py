from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

from fraud_detection.serving.llm import ModelEndpoint, OpenAICompatibleReviewer
from fraud_detection.serving.model import JoblibTraditionalRiskModel
from fraud_detection.serving.orchestrator import DecisionPolicy, FraudDecisionOrchestrator
from fraud_detection.serving.prompt import FraudPromptBuilder, PromptComponents
from fraud_detection.serving.rules import RuleEngine, RuleEngineConfig
from fraud_detection.serving.schemas import FinalDecision
from fraud_detection.serving.state import RedisEvidenceStore, RequestEvidenceStore


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def build_orchestrator(config_path: str | Path) -> FraudDecisionOrchestrator:
    path = Path(config_path)
    config = _expand(yaml.safe_load(path.read_text(encoding="utf-8")))
    root = path.resolve().parent.parent

    configured_model_path = os.environ.get(
        "FRAUD_MODEL_ARTIFACT", config["traditional_model"]["artifact_path"]
    )
    model_path = _resolve(root, configured_model_path)
    model = JoblibTraditionalRiskModel(
        model_path,
        model_version=str(config["traditional_model"]["version"]),
    )

    rule_values = config["rules"]
    rules = RuleEngine(
        RuleEngineConfig(
            hard_amount_limit=float(rule_values["hard_amount_limit"]),
            burst_count_10m=int(rule_values["burst_count_10m"]),
            blocked_countries=frozenset(rule_values.get("blocked_countries", [])),
            blocked_payment_methods=frozenset(
                rule_values.get("blocked_payment_methods", [])
            ),
        )
    )

    prompt_values = config["prompt"]
    component_values = prompt_values.get("components", {})
    prompt_builder = FraudPromptBuilder(
        _resolve(root, prompt_values["guidance_path"]),
        _resolve(root, prompt_values["calibration_path"]),
        prompt_version=str(prompt_values["version"]),
        target_input_tokens=int(prompt_values["target_input_tokens"]),
        components=PromptComponents(
            include_history=bool(component_values.get("include_history", True)),
            include_historical_summary=bool(
                component_values.get("include_historical_summary", True)
            ),
            include_guidance=bool(component_values.get("include_guidance", True)),
            include_calibration_examples=bool(
                component_values.get("include_calibration_examples", True)
            ),
            include_upstream_context=bool(
                component_values.get("include_upstream_context", False)
            ),
        ),
    )

    llm_values = config["llm"]
    primary = ModelEndpoint(
        base_url=os.environ.get("LLM_BASE_URL", llm_values["primary"]["base_url"]),
        model=os.environ.get("LLM_MODEL_ID", llm_values["primary"]["model"]),
    )
    fallback_values = llm_values.get("fallback")
    fallback = None
    if fallback_values and fallback_values.get("enabled"):
        fallback = ModelEndpoint(
            base_url=os.environ.get(
                "LLM_FALLBACK_BASE_URL", fallback_values["base_url"]
            ),
            model=os.environ.get("LLM_FALLBACK_MODEL_ID", fallback_values["model"]),
        )
    reviewer = OpenAICompatibleReviewer(
        primary,
        fallback=fallback,
        timeout_seconds=float(llm_values["timeout_seconds"]),
        max_retries=int(llm_values["max_retries"]),
        circuit_failure_threshold=int(llm_values["circuit_failure_threshold"]),
        circuit_recovery_seconds=float(llm_values["circuit_recovery_seconds"]),
    )

    evidence_values = config["evidence_store"]
    evidence_backend = os.environ.get(
        "FRAUD_EVIDENCE_BACKEND", str(evidence_values["backend"])
    )
    if evidence_backend == "redis":
        redis_url = os.environ.get("FRAUD_REDIS_URL", str(evidence_values["redis_url"]))
        if "$" in redis_url:
            raise ValueError("FRAUD_REDIS_URL must be set for the production Redis backend")
        evidence_store = RedisEvidenceStore.from_url(
            redis_url,
            key_prefix=str(evidence_values["key_prefix"]),
            max_events=int(evidence_values["max_events"]),
            lookback_days=int(evidence_values["lookback_days"]),
            ttl_days=int(evidence_values["ttl_days"]),
            timeout_ms=float(evidence_values["timeout_ms"]),
        )
    elif evidence_backend == "request_debug":
        evidence_store = RequestEvidenceStore()
    else:
        raise ValueError(f"Unsupported evidence_store backend: {evidence_backend}")

    policy_values = config["policy"]
    policy = DecisionPolicy(
        policy_version=str(policy_values["version"]),
        upstream_block_threshold=float(policy_values["upstream_block_threshold"]),
        review_score_lower=float(policy_values["review_score_lower"]),
        review_score_upper=float(policy_values["review_score_upper"]),
        review_risk_level_threshold=int(policy_values["review_risk_level_threshold"]),
        review_burst_count_1h=int(policy_values["review_burst_count_1h"]),
        review_high_amount=float(policy_values["review_high_amount"]),
        evidence_failure_action=FinalDecision(policy_values["evidence_failure_action"]),
    )
    return FraudDecisionOrchestrator(
        model=model,
        rules=rules,
        reviewer=reviewer,
        prompt_builder=prompt_builder,
        policy=policy,
        evidence_store=evidence_store,
    )


def resolved_config_json(config_path: str | Path) -> str:
    config = _expand(yaml.safe_load(Path(config_path).read_text(encoding="utf-8")))
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path

