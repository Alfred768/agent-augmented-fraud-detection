from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Protocol

from fraud_detection.serving.schemas import TransactionEvent


class EvidenceStoreError(RuntimeError):
    """Raised when the online evidence snapshot cannot be loaded safely."""


@dataclass(frozen=True)
class HistorySnapshot:
    events: tuple[TransactionEvent, ...]
    source: str
    version: str | None = None


class EvidenceLookupRequest(Protocol):
    current_transaction: TransactionEvent


class EvidenceStore(Protocol):
    async def load(self, request: EvidenceLookupRequest) -> HistorySnapshot: ...

    async def ready(self) -> bool: ...

    async def close(self) -> None: ...


class RequestEvidenceStore:
    """Use caller-supplied history for offline replay and local debugging only."""

    async def load(self, request: EvidenceLookupRequest) -> HistorySnapshot:
        return HistorySnapshot(
            events=tuple(getattr(request, "related_history", ())),
            source="request_debug",
            version="request-v1",
        )

    async def close(self) -> None:
        return None

    async def ready(self) -> bool:
        return True


class InMemoryEvidenceStore:
    """Deterministic state-store substitute for tests and single-process demos."""

    def __init__(self, events: Iterable[TransactionEvent] = (), *, max_events: int = 1000) -> None:
        self.max_events = max_events
        self._events = list(events)
        self._lock = asyncio.Lock()

    async def load(self, request: EvidenceLookupRequest) -> HistorySnapshot:
        current = request.current_transaction
        async with self._lock:
            related = [
                item
                for item in self._events
                if item.event_time < current.event_time
                and (
                    item.customer_id == current.customer_id
                    or item.terminal_id == current.terminal_id
                )
            ]
        related.sort(key=lambda item: (item.event_time, item.transaction_id))
        return HistorySnapshot(
            events=tuple(related[-self.max_events :]),
            source="memory",
            version="memory-v1",
        )

    async def append_many(self, events: Iterable[TransactionEvent]) -> None:
        async with self._lock:
            self._events.extend(events)

    async def close(self) -> None:
        return None

    async def ready(self) -> bool:
        return True


class RedisEvidenceStore:
    """Bounded recent-event state backed by Redis sorted sets.

    A production event stream should call ``append_many`` after events become visible to the risk
    policy. The synchronous decision path is read-only: it performs two bounded reads (customer and
    terminal), deduplicates the results, and rejects events that are not strictly prior.
    """

    def __init__(
        self,
        client: Any,
        *,
        key_prefix: str = "fraud:evidence:v1",
        max_events: int = 1000,
        lookback_days: int = 30,
        ttl_days: int = 45,
        error_types: tuple[type[BaseException], ...] = (OSError, TimeoutError),
    ) -> None:
        self.client = client
        self.key_prefix = key_prefix.rstrip(":")
        self.max_events = max_events
        self.lookback_days = lookback_days
        self.ttl_seconds = int(timedelta(days=ttl_days).total_seconds())
        self.error_types = error_types

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        key_prefix: str,
        max_events: int,
        lookback_days: int,
        ttl_days: int,
        timeout_ms: float,
    ) -> RedisEvidenceStore:
        try:
            import redis.asyncio as redis
            from redis.exceptions import RedisError
        except ImportError as exc:  # pragma: no cover - depends on serving extra
            raise RuntimeError(
                "Redis evidence storage requires `pip install -e '.[serving]'`"
            ) from exc
        timeout_seconds = timeout_ms / 1000
        client = redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=timeout_seconds,
            socket_timeout=timeout_seconds,
            health_check_interval=30,
        )
        return cls(
            client,
            key_prefix=key_prefix,
            max_events=max_events,
            lookback_days=lookback_days,
            ttl_days=ttl_days,
            error_types=(RedisError, OSError, TimeoutError),
        )

    async def load(self, request: EvidenceLookupRequest) -> HistorySnapshot:
        current = request.current_transaction
        current_score = current.event_time.timestamp()
        minimum_score = current_score - timedelta(days=self.lookback_days).total_seconds()
        customer_key = self._key("customer", current.customer_id)
        terminal_key = self._key("terminal", current.terminal_id)
        try:
            async with self.client.pipeline(transaction=False) as pipeline:
                for key in (customer_key, terminal_key):
                    pipeline.zrevrangebyscore(
                        key,
                        f"({current_score}",
                        minimum_score,
                        start=0,
                        num=self.max_events,
                    )
                customer_rows, terminal_rows = await pipeline.execute()
        except Exception as exc:
            raise EvidenceStoreError("redis_evidence_read_failed") from exc

        by_transaction: dict[str, TransactionEvent] = {}
        try:
            for raw in [*customer_rows, *terminal_rows]:
                event = TransactionEvent.model_validate_json(raw)
                if event.event_time < current.event_time:
                    by_transaction[event.transaction_id] = event
        except (TypeError, ValueError) as exc:
            raise EvidenceStoreError("redis_evidence_decode_failed") from exc

        events = sorted(
            by_transaction.values(), key=lambda item: (item.event_time, item.transaction_id)
        )
        return HistorySnapshot(
            events=tuple(events[-self.max_events :]),
            source="redis",
            version=self.key_prefix,
        )

    async def append_many(self, events: Iterable[TransactionEvent]) -> None:
        rows = list(events)
        if not rows:
            return
        try:
            async with self.client.pipeline(transaction=False) as pipeline:
                for event in rows:
                    encoded = event.model_dump_json()
                    score = event.event_time.timestamp()
                    for key in (
                        self._key("customer", event.customer_id),
                        self._key("terminal", event.terminal_id),
                    ):
                        pipeline.zadd(key, {encoded: score})
                        pipeline.zremrangebyrank(key, 0, -(self.max_events + 1))
                        pipeline.expire(key, self.ttl_seconds)
                await pipeline.execute()
        except Exception as exc:
            raise EvidenceStoreError("redis_evidence_write_failed") from exc

    async def close(self) -> None:
        await self.client.aclose()

    async def ready(self) -> bool:
        try:
            return bool(await self.client.ping())
        except self.error_types:
            return False

    def _key(self, entity: str, identifier: str) -> str:
        return f"{self.key_prefix}:{entity}:{identifier}"


def snapshot_json(snapshot: HistorySnapshot) -> str:
    """Stable representation useful for state-store parity tests and manifests."""
    return json.dumps(
        [json.loads(event.model_dump_json()) for event in snapshot.events],
        sort_keys=True,
        separators=(",", ":"),
    )
