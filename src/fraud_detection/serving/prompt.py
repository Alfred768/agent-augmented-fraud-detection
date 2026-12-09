from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fraud_detection.serving.features import PreparedEvidence, prepare_online_evidence
from fraud_detection.serving.schemas import RiskDecisionRequest, TransactionEvent

OUTPUT_CONTRACT = "Return exactly one line: RISK_LEVEL: N where N is an integer from 1 to 5."


def _public_event(event: TransactionEvent) -> dict[str, Any]:
    """Keep decision evidence while excluding raw customer/device identifiers."""
    return {
        "transaction_id": event.transaction_id,
        "event_time": event.event_time.isoformat(),
        "amount": event.amount,
        "currency": event.currency,
        "merchant_category": event.merchant_category,
        "channel": event.channel,
        "country": event.country,
        "payment_method": event.payment_method,
        "destination_id": event.destination_id,
    }


@dataclass(frozen=True)
class PromptPackage:
    messages: list[dict[str, str]]
    approximate_tokens: int
    history_events: int
    prompt_version: str
    components: dict[str, bool]


@dataclass(frozen=True)
class PromptComponents:
    """Model-visible prompt sections used for controlled prompt ablations."""

    include_history: bool = True
    include_historical_summary: bool = True
    include_guidance: bool = True
    include_calibration_examples: bool = True
    include_upstream_context: bool = False

    def as_dict(self) -> dict[str, bool]:
        values = {
            "current_transaction": True,
            "recent_transaction_history": self.include_history,
            "engineered_historical_summary": self.include_historical_summary,
            "fraud_review_guidance": self.include_guidance,
            "calibration_examples": self.include_calibration_examples,
        }
        # Preserve the serialized identity of all pre-v3 prompt variants.
        if self.include_upstream_context:
            values["upstream_router_context"] = True
        return values


class FraudPromptBuilder:
    def __init__(
        self,
        guidance_path: str | Path,
        calibration_path: str | Path,
        *,
        prompt_version: str,
        target_input_tokens: int = 7000,
        characters_per_token: float = 3.5,
        components: PromptComponents | None = None,
    ) -> None:
        self.guidance = Path(guidance_path).read_text(encoding="utf-8").strip()
        self.calibration_examples = json.loads(
            Path(calibration_path).read_text(encoding="utf-8")
        )
        self.prompt_version = prompt_version
        self.target_input_tokens = target_input_tokens
        self.characters_per_token = characters_per_token
        self.max_characters = int(target_input_tokens * characters_per_token)
        self.components = components or PromptComponents()

    def build(self, request: RiskDecisionRequest) -> PromptPackage:
        """Compatibility entry point for offline replay and prompt-dataset construction."""
        evidence = prepare_online_evidence(
            request.current_transaction,
            request.related_history,
            evidence_source="request_debug",
            evidence_version="request-v1",
        )
        return self.build_prepared(
            evidence,
            upstream_context=request.upstream_metadata,
        )

    def build_prepared(
        self,
        evidence: PreparedEvidence,
        *,
        upstream_context: Mapping[str, Any] | None = None,
    ) -> PromptPackage:
        current = evidence.current_transaction
        # Terminal-level events from other customers are useful aggregate features but must never
        # be disclosed in a customer prompt. Coinbase describes recent activity for the reviewed
        # guest, so only that customer's strictly prior events are rendered.
        history = evidence.customer_history
        base_payload: dict[str, Any] = {
            "current_transaction": _public_event(current),
        }
        if self.components.include_upstream_context:
            base_payload["upstream_context"] = _public_upstream_context(
                upstream_context or {}
            )
        if self.components.include_historical_summary:
            base_payload["historical_summary"] = evidence.historical_summary
        if self.components.include_history:
            base_payload["strictly_prior_transactions"] = []

        system_sections = [
            "You are a constrained payment-risk reviewer. Use only supplied evidence."
        ]
        if self.components.include_guidance:
            system_sections.append(self.guidance)
        system_sections.append(OUTPUT_CONTRACT)
        system = "\n\n".join(system_sections)
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        if self.components.include_calibration_examples:
            for example in self.calibration_examples:
                messages.extend(
                    [
                        {
                            "role": "user",
                            "content": json.dumps(
                                example["input"], separators=(",", ":")
                            ),
                        },
                        {"role": "assistant", "content": example["output"]},
                    ]
                )

        # Preserve the most recent events when the history exceeds the token budget. Tokenizer-exact
        # validation is performed when building the frozen benchmark; this limit protects serving.
        selected: list[dict[str, Any]] = []
        if self.components.include_history:
            for event in reversed(history):
                candidate = [_public_event(event), *selected]
                base_payload["strictly_prior_transactions"] = candidate
                user_content = json.dumps(base_payload, separators=(",", ":"))
                candidate_messages = [
                    *messages,
                    {"role": "user", "content": user_content},
                ]
                characters = sum(len(item["content"]) for item in candidate_messages)
                if characters > self.max_characters:
                    break
                selected = candidate
            base_payload["strictly_prior_transactions"] = selected
        messages.append(
            {"role": "user", "content": json.dumps(base_payload, separators=(",", ":"))}
        )
        characters = sum(len(item["content"]) for item in messages)
        return PromptPackage(
            messages=messages,
            approximate_tokens=max(1, int(characters / self.characters_per_token)),
            history_events=len(selected),
            prompt_version=self.prompt_version,
            components=self.components.as_dict(),
        )


def _public_upstream_context(values: Mapping[str, Any]) -> dict[str, Any]:
    """Expose only the frozen router facts that are safe model evidence."""
    raw_score = values.get("upstream_score")
    score: float | None = None
    if raw_score is not None:
        candidate = float(raw_score)
        if not math.isfinite(candidate) or not 0.0 <= candidate <= 1.0:
            raise ValueError("upstream_score must be finite and between 0 and 1")
        score = candidate
    raw_action = values.get("upstream_action")
    action = None if raw_action is None else str(raw_action)
    return {
        "score": score,
        "action": action,
        "interpretation": (
            "A frozen upstream-model signal, not ground truth. Use it with the supplied "
            "transaction and strictly prior evidence."
        ),
    }

