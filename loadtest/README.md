# Load testing

Generate `payloads.jsonl` from held-out or fully synthetic requests. Never load-test production with
raw customer identifiers. Start the service and seed trusted evidence once, then measure the two
frameworks separately.

Framework A runs state retrieval, features, rules, traditional inference, routing, and optional
review inside one service boundary:

```bash
docker compose -f deploy/docker-compose.yaml exec risk-service \
  python scripts/seed_evidence_store.py loadtest/evidence_seed.json
locust -f loadtest/locustfile.py --host http://localhost:8080
```

Framework B accepts an already-frozen upstream action and retrieves evidence only for `review`:

```bash
LOADTEST_ENDPOINT=/v1/risk/post-route/decide \
LOADTEST_PAYLOADS=loadtest/one_post_route_review.json \
locust -f loadtest/locustfile.py --host http://localhost:8080
```

Before load testing, verify the complete two-call behavior with the bundled upstream-stack
emulator:

```bash
python scripts/run_post_route_flow.py loadtest/one_request.json \
  --base-url http://localhost:8080
```

The emulator endpoint is for reproducible project testing. In a real integration, the existing
fraud service owns that upstream route and sends the same versioned contract to the agent service.

Without `LOADTEST_PAYLOADS`, Locust uses the single synthetic `one_request.json` fixture. Set the
environment variable to a JSON array or JSONL workload for capacity measurements.

For Framework B, test three separate mixes (`allow`, `block`, and `review`). Allow and block must
show `evidence_source=not_read`, zero state/prompt/LLM time, and no LLM traffic. The response
`latency.total_ms` measures only the post-route service. If the caller supplies
`upstream_latency_ms`, `latency.combined_total_ms` is the comparable transaction-to-decision time.
Never compare Framework B's post-route `total_ms` directly with Framework A's integrated
`total_ms`.

The Redis-backed service ignores `related_history` in the decision request; the seed step simulates
the trusted event-stream consumer for local testing. Run separate traffic mixes for non-reviewed
and LLM-reviewed transactions. Report throughput, error/fallback rate, queue time, and P50/P95/P99
for state read, evidence preparation, prompt construction, total risk-service, traditional-model,
and LLM-request latency. Warm all replicas before measuring steady state. Add cold-start,
state-store impairment, and scale-out tests separately.

The canonical serving acceptance target is the project SLO in `configs/production.yaml`; Coinbase's
reported comparison was 0.683 seconds P50 and 1.036 seconds P99 for the online LLM request.

