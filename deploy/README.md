# Deployment runbook

This directory rehearses the published Coinbase serving shape: a merged Qwen3.5-9B checkpoint behind Ray Serve LLM/vLLM on L40S workers, autoscaling from 2 to 8, plus a separate risk orchestrator. Coinbase says streaming history is supplied to its serving layer but does not disclose its online-state implementation. This project uses a bounded Redis evidence store as an explicit substitute. Replace every placeholder with an immutable artifact, image digest, and cloud resource.

The sample API has no public authentication layer. Deploy it only on a private network behind the
organization's authenticated service gateway, workload identity/mTLS, rate limits, and audit
controls. Never expose the vLLM endpoint directly to customers.

## 1. Promote a release bundle

The release directory must contain:

```text
release/<release-id>/
  traditional/model.joblib
  traditional/artifact_manifest.json
  qwen3.5-9b-fraud-rlvr/       # selected LoRA merged into pinned base
  configs/production.yaml
  configs/prompt/*
  model-card.md
  test-scorecard.json
  load-test.json
```

Verify hashes and update `configs/production.yaml` with the selected router and thresholds. Never deploy notebook working directories.

## 2. Rehearse on one GPU server

Choose and record a tested immutable vLLM image compatible with Qwen3.5 and the host driver:

```bash
export VLLM_IMAGE='<registry>/<image>@sha256:<digest>'
export MERGED_MODEL_DIR='/absolute/path/to/release/qwen3.5-9b-fraud-rlvr'
export TRADITIONAL_MODEL_DIR='/absolute/path/to/release/traditional'
docker compose -f deploy/docker-compose.yaml up --build
```

Check readiness and submit a synthetic request:

```bash
docker compose -f deploy/docker-compose.yaml exec risk-service \
  python scripts/seed_evidence_store.py loadtest/evidence_seed.json
curl -fsS http://localhost:8080/health/ready
curl -fsS -X POST http://localhost:8080/v1/risk/decide \
  -H 'content-type: application/json' \
  --data @loadtest/one_request.json
```

Generate de-identified/synthetic payloads, then run Locust headlessly:

```bash
LOADTEST_PAYLOADS=loadtest/payloads.jsonl \
locust -f loadtest/locustfile.py --headless --host http://localhost:8080 \
  --users 50 --spawn-rate 5 --run-time 10m --csv reports/loadtest
```

Repeat separately for non-review and review-heavy mixes, cold start, steady state, scale-out, endpoint failure, and overload.

The seed command is only for local, de-identified load tests. A production event-stream consumer
must write eligible completed/attempted events to the same versioned evidence contract. The
production Redis backend ignores the request's deprecated `related_history` field so a caller
cannot manufacture its own fraud evidence.

Measure at least these service stages independently: evidence-state read, evidence preparation,
rules, traditional model, routing, prompt construction, LLM request, response policy, and total
risk-service time. Coinbase's reported 0.683-second P50 is an end-to-end **LLM-request** latency,
not a published bound for history retrieval plus the complete payment-risk flow. This project
records both `llm_ms` and a broader `total_ms`; network time before request validation and the
upstream event-stream write remain outside `total_ms` and must be measured by the calling service.

## 3. Ray Serve deployment

Mount the model artifacts at the paths named in `deploy/ray_serve/serve_config.yaml`, install the repository with the `serving,ray` extras in the runtime image, then:

```bash
serve run deploy/ray_serve/serve_config.yaml
```

Use a cluster-level metrics backend; per-process `/metrics` alone is not a complete multi-replica view. Confirm the OpenAI-compatible model route, risk-service readiness, replica health, autoscaling bounds, and graceful shutdown behavior.

## 4. Anyscale managed service

Create an immutable image containing this package and a compatible Ray/vLLM stack. Copy `deploy/anyscale/service.yaml`, fill the organization-specific image, compute, cloud, project, private model URI, and secret bindings, then validate against the pinned Anyscale CLI and deploy:

```bash
anyscale service deploy -f deploy/anyscale/service.yaml
```

Platform schemas change; export the resolved service configuration and CLI version into the release manifest.

## 5. Traffic progression

1. Shadow 100% of eligible evidence with Qwen decisions ignored.
2. Verify prompt parity, parse/fallback rate, latency, capacity, and disagreement.
3. Canary a small eligible fraction with automatic fraud, false-decline, latency, and error guardrails.
4. Ramp gradually; stop or roll back automatically when a guardrail trips.
5. Run a randomized treatment/control experiment before claiming causal business impact.

Rollback restores the previous compatible model, prompt, parser, router, rules, features, and thresholds—not only the Qwen weights.

