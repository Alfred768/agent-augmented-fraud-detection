from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

from locust import HttpUser, between, task

PAYLOAD_PATH = Path(os.environ.get("LOADTEST_PAYLOADS", "loadtest/one_request.json"))
ENDPOINT = os.environ.get("LOADTEST_ENDPOINT", "/v1/risk/decide")
if PAYLOAD_PATH.suffix.lower() == ".json":
    loaded = json.loads(PAYLOAD_PATH.read_text(encoding="utf-8"))
    PAYLOADS = loaded if isinstance(loaded, list) else [loaded]
else:
    PAYLOADS = [
        json.loads(line)
        for line in PAYLOAD_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
if not PAYLOADS:
    raise ValueError(f"No load-test payloads found in {PAYLOAD_PATH}")
PAYLOAD_ITERATOR = itertools.cycle(PAYLOADS)


class FraudRiskUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def decide(self) -> None:
        payload = next(PAYLOAD_ITERATOR)
        with self.client.post(
            ENDPOINT,
            json=payload,
            name=ENDPOINT,
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"status={response.status_code}")
                return
            body = response.json()
            if body.get("decision") not in {"allow", "block"}:
                response.failure("invalid decision contract")

