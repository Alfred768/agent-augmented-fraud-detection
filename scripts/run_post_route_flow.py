"""Exercise Framework B across its explicit upstream and agent-service boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def _post(base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{path} returned HTTP {exc.code}: {detail}") from exc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "payload",
        nargs="?",
        default="loadtest/one_request.json",
        help="Framework A request containing request_id and current_transaction",
    )
    parser.add_argument("--base-url", default="http://localhost:8080")
    args = parser.parse_args()

    transaction_request = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    route = _post(args.base_url, "/v1/risk/upstream/route", transaction_request)
    print(json.dumps({"stage": "upstream_route", "result": route}, indent=2))

    if route["upstream_action"] != "review":
        print(
            json.dumps(
                {
                    "stage": "terminal_upstream_action",
                    "decision": route["upstream_action"],
                    "agent_called": False,
                },
                indent=2,
            )
        )
        return

    post_route_request = {
        "request_id": f"{transaction_request['request_id']}-agent",
        "current_transaction": transaction_request["current_transaction"],
        "upstream_action": route["upstream_action"],
        "upstream_score": route["upstream_score"],
        "upstream_rule_hits": route["upstream_rule_hits"],
        "upstream_model_version": route["upstream_model_version"],
        "upstream_policy_version": route["upstream_policy_version"],
        "upstream_latency_ms": route["latency"]["total_ms"],
        "upstream_metadata": {"route_reason": route["route_reason"]},
    }
    decision = _post(
        args.base_url, "/v1/risk/post-route/decide", post_route_request
    )
    print(json.dumps({"stage": "post_route_agent", "result": decision}, indent=2))


if __name__ == "__main__":
    main()
