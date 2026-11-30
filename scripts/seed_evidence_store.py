from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from fraud_detection.serving.schemas import TransactionEvent
from fraud_detection.serving.state import RedisEvidenceStore


def _records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else [payload]
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


async def _run(path: Path) -> None:
    url = os.environ.get("FRAUD_REDIS_URL")
    if not url:
        raise RuntimeError("FRAUD_REDIS_URL is required")
    store = RedisEvidenceStore.from_url(
        url,
        key_prefix=os.environ.get("FRAUD_EVIDENCE_KEY_PREFIX", "fraud:evidence:v1"),
        max_events=1000,
        lookback_days=30,
        ttl_days=45,
        timeout_ms=1000,
    )
    unique: dict[str, TransactionEvent] = {}
    for record in _records(path):
        candidates = record.get("related_history")
        if candidates is None and "transaction_id" in record:
            candidates = [record]
        for raw in candidates or []:
            event = TransactionEvent.model_validate(raw)
            unique[event.transaction_id] = event
    try:
        await store.append_many(unique.values())
    finally:
        await store.close()
    print(f"Seeded {len(unique)} unique historical events from {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed synthetic/de-identified history into the local Redis evidence store."
    )
    parser.add_argument("payloads", type=Path)
    args = parser.parse_args()
    asyncio.run(_run(args.payloads))


if __name__ == "__main__":
    main()
