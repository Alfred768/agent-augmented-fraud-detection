from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from fraud_detection.serving.prompt import PromptPackage

RISK_PATTERN = re.compile(r"^RISK_LEVEL:\s*([1-5])$")


def parse_risk_level(text: str) -> int | None:
    match = RISK_PATTERN.fullmatch(text.strip())
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class ModelEndpoint:
    base_url: str
    model: str


@dataclass(frozen=True)
class LLMReviewResult:
    risk_level: int
    raw_response: str
    model_used: str
    elapsed_ms: float
    retries: int
    prompt_tokens: int | None
    completion_tokens: int | None


class LLMReviewFailure(RuntimeError):
    def __init__(self, reason: str, attempts: int, elapsed_ms: float = 0.0) -> None:
        super().__init__(reason)
        self.reason = reason
        self.attempts = attempts
        self.elapsed_ms = elapsed_ms


class OpenAICompatibleReviewer:
    """Bounded reviewer with retry and optional fallback endpoint.

    Retries are limited to transient network, capacity, and 5xx failures. Invalid model output is
    not repeatedly sampled because deterministic serving should surface the contract violation.
    """

    def __init__(
        self,
        primary: ModelEndpoint,
        *,
        fallback: ModelEndpoint | None = None,
        timeout_seconds: float = 1.2,
        max_retries: int = 1,
        circuit_failure_threshold: int = 5,
        circuit_recovery_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.circuit_failure_threshold = circuit_failure_threshold
        self.circuit_recovery_seconds = circuit_recovery_seconds
        self.client = client or httpx.AsyncClient(timeout=timeout_seconds)
        self._state_lock = asyncio.Lock()
        self._consecutive_primary_failures = 0
        self._primary_open_until = 0.0

    async def close(self) -> None:
        await self.client.aclose()

    async def _call(self, endpoint: ModelEndpoint, prompt: PromptPackage) -> LLMReviewResult:
        started = time.perf_counter()
        response = await self.client.post(
            endpoint.base_url.rstrip("/") + "/v1/chat/completions",
            json={
                "model": endpoint.model,
                "messages": prompt.messages,
                "temperature": 0,
                "max_tokens": 8,
                "stream": False,
                # Qwen3.5 thinks by default. The payment-path contract requires a direct,
                # bounded response and rejects hidden/visible reasoning text.
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload: dict[str, Any] = response.json()
        raw = str(payload["choices"][0]["message"]["content"]).strip()
        risk_level = parse_risk_level(raw)
        if risk_level is None:
            raise LLMReviewFailure(
                "invalid_output_format",
                attempts=1,
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        usage = payload.get("usage", {})
        return LLMReviewResult(
            risk_level=risk_level,
            raw_response=raw,
            model_used=endpoint.model,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            retries=0,
            prompt_tokens=_optional_int(usage.get("prompt_tokens")),
            completion_tokens=_optional_int(usage.get("completion_tokens")),
        )

    async def review(self, prompt: PromptPackage) -> LLMReviewResult:
        review_started = time.perf_counter()
        primary_available = await self._primary_is_available()
        endpoints = [*([self.primary] if primary_available else [])]
        if self.fallback:
            endpoints.append(self.fallback)
        if not endpoints:
            raise LLMReviewFailure("circuit_open", attempts=0)
        attempts = 0
        last_reason = "circuit_open" if not primary_available else "unknown"
        for endpoint in endpoints:
            endpoint_failed = False
            for retry in range(self.max_retries + 1):
                attempts += 1
                try:
                    result = await self._call(endpoint, prompt)
                    if endpoint == self.primary:
                        await self._record_primary_success()
                    return LLMReviewResult(
                        **{
                            **result.__dict__,
                            "elapsed_ms": (time.perf_counter() - review_started) * 1000,
                            "retries": attempts - 1,
                        }
                    )
                except LLMReviewFailure as exc:
                    # Invalid deterministic output is not resampled from the same endpoint, but a
                    # separately configured fallback model may still satisfy the contract.
                    last_reason = exc.reason
                    endpoint_failed = True
                    break
                except (httpx.TimeoutException, httpx.NetworkError) as exc:
                    last_reason = type(exc).__name__
                    endpoint_failed = True
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    if status not in {408, 409, 429} and status < 500:
                        raise LLMReviewFailure(
                            f"non_retryable_http_{status}",
                            attempts,
                            elapsed_ms=(time.perf_counter() - review_started) * 1000,
                        ) from exc
                    last_reason = f"http_{status}"
                    endpoint_failed = True
                if retry < self.max_retries:
                    await asyncio.sleep(0.05 * (2**retry))
            if endpoint == self.primary and endpoint_failed:
                await self._record_primary_failure()
        raise LLMReviewFailure(
            last_reason,
            attempts,
            elapsed_ms=(time.perf_counter() - review_started) * 1000,
        )

    async def _primary_is_available(self) -> bool:
        async with self._state_lock:
            return time.monotonic() >= self._primary_open_until

    async def _record_primary_success(self) -> None:
        async with self._state_lock:
            self._consecutive_primary_failures = 0
            self._primary_open_until = 0.0

    async def _record_primary_failure(self) -> None:
        async with self._state_lock:
            self._consecutive_primary_failures += 1
            if self._consecutive_primary_failures >= self.circuit_failure_threshold:
                self._primary_open_until = time.monotonic() + self.circuit_recovery_seconds
                self._consecutive_primary_failures = 0


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None

