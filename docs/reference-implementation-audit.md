# Reference implementation audit

Reviewed on 2026-10-14. Exact upstream revisions are recorded in
`references/upstreams.yaml`.

## Bottom line

The current repository is not yet a full production implementation. It is a
small orchestration scaffold with some reusable modules. The criticism that the
notebooks are too thin is valid because several notebook steps call incomplete
or unproven infrastructure, not because short cells are inherently wrong.

A mature production repository normally keeps notebooks readable and moves the
long-lived implementation into tested packages, jobs, services, infrastructure
configuration, and runbooks. The reference projects confirm that pattern:

| Reference notebook | Code cells | Code lines | Largest code cell | What it proves |
|---|---:|---:|---:|---|
| Our original `01_traditional_fraud.ipynb` | 5 | 58 | 19 | The original lesson mixed ingestion and modeling |
| Fraud Handbook baseline modeling | 27 | 349 | 71 | Full teaching walkthrough |
| Fraud Handbook validation strategies | 54 | 664 | 69 | Detailed temporal validation lesson |
| Feast GCP fraud tutorial | 30 | 325 | 47 | Cloud feature-store walkthrough |
| MLRun train/test pipeline | 9 | 81 | 37 | Thin notebook over reusable pipeline code |
| MLRun real-time serving pipeline | 13 | 93 | 17 | Thin notebook can still orchestrate real services |

Notebook length is therefore only a symptom. The acceptance test is whether a
cell invokes a complete, tested implementation and produces auditable artifacts.

## References selected for this project

### 0. Fraud Detection Handbook raw simulator snapshot: canonical dataset

The main learning path now uses the complete 183-day snapshot from the
Handbook's official `simulated-data-raw` repository, pinned at commit
`6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a`. OPTIONAL 01 downloads all
daily batches, checks 1,754,155 rows and 14,681 fraud rows, records source-file
hashes, converts the native fields through the tested pandas adapter, and writes
one canonical Parquet plus provenance manifest.

The raw repository has no license file. Do not vendor or redistribute the
dataset from this project. Python pickle is unsafe for untrusted input, so the
notebook loads only commit-pinned files from the official repository.

### 1. Fraud Detection Handbook: statistical and fraud-method baseline

Use it to understand and independently implement:

- time-ordered customer and terminal rolling features;
- delayed fraud-label windows;
- chronological and prequential validation;
- precision/recall plus daily review-capacity metrics;
- imbalanced-learning experiments and reproducible comparisons.

Its notebook code is GPL-3.0. This project should cite the method and implement
its own interfaces and tests unless the whole downstream licensing decision is
made explicitly. It is a teaching benchmark, not a feature store or a live
payment system.

### 2. Feast and the Feast GCP fraud tutorial: offline/online feature parity

Use the official Feast API and concepts for:

- point-in-time historical feature retrieval;
- materialization into a low-latency online store;
- entity and feature-view definitions;
- feature logging and validation;
- training/serving skew checks.

The old GCP tutorial is useful as a full notebook comparison, but its repository
has no license file. It is therefore read-only evidence here. New code should be
built against the licensed Feast package and current official documentation.

### 3. MLRun fraud demo: notebook-to-production separation

This Apache-2.0 project demonstrates the structure our notebooks should adopt:

- notebooks express the learning sequence and submit work;
- `src/` contains training, feature retrieval, workflows, and serving;
- tests validate reusable transformations;
- a feature-store graph connects batch training with real-time serving.

It is a useful structural template. Its fraud model and infrastructure are not
a Coinbase reproduction and must not be presented as one.

### 4. SkyRL: canonical RL implementation base

The pinned SkyRL revision contains all of the public building blocks Coinbase
named:

- a Qwen3.5-9B Megatron/DAPO launcher;
- GRPO and LoRA examples;
- vLLM rollout generation;
- custom deterministic text environments;
- resume/checkpoint/export controls;
- GPU CI for supported model paths.

We should adapt those files instead of inventing a training loop. There is still
no public Coinbase recipe. The upstream Qwen3.5-9B example targets 8xH100, while
Coinbase reports a private LoRA configuration that ran on one RTX PRO 6000 96GB.
Combining the upstream 9B, LoRA, and custom-environment examples is an informed
reproduction, but it becomes validated only after a real one-GPU run.

The comparison already found a concrete defect in our previous launcher:
current SkyRL rejects non-empty `generator.chat_template_kwargs` when
`generator.batched=true`. This is why upstream-source comparison and a pinned
commit are mandatory.

### 5. Ray Serve LLM, MLflow, and Feast: lifecycle infrastructure

Use their official APIs rather than handwritten substitutes for:

- autoscaled vLLM serving and health-aware request routing;
- experiment tracking, artifacts, model versions, and promotion;
- feature definitions, offline joins, and online retrieval.

These libraries do not supply Coinbase's rules, labels, thresholds, prompt, or
fraud policy. Those remain project-owned and must be selected using validation
data and recorded in a versioned decision bundle.

## What we will copy, adapt, or write ourselves

| Layer | Starting reference | Action |
|---|---|---|
| Temporal fraud features | Fraud Detection Handbook | Clean-room reimplementation plus leakage tests |
| Offline/online features | Feast official package | Use directly; write project feature definitions |
| Pipeline organization | MLRun fraud demo | Adapt module/notebook/job separation |
| Traditional model | Fraud Handbook methodology + LightGBM/CatBoost APIs | Implement and benchmark; do not copy a toy classifier |
| Routing | No public Coinbase code | Implement deterministic constrained policy |
| Prompt construction | Coinbase architecture only | Implement from public fields; version every template |
| RL environment | SkyRL custom environment example | Adapt with deterministic fraud reward and tests |
| GRPO launcher | SkyRL Qwen3.5-9B + LoRA examples | Adapt at pinned commit; validate on target GPU |
| Serving | Ray Serve LLM | Use official deployment API and vLLM contract |
| Tracking/registry | MLflow | Use official client and immutable artifact manifests |
| Monitoring | Prometheus/Ray/feature logs | Implement service and delayed-label dashboards |

## Current gap against the references

| Area | Current state | Required production implementation |
|---|---|---|
| Data | In-memory adapters | Versioned ingestion, maturity snapshots, quarantine, lineage |
| Features | Pandas rolling code | Feast definitions, scalable batch job, online state, parity suite |
| Traditional model | One sklearn baseline | LightGBM/CatBoost comparison, temporal tuning, calibration, registry |
| Evaluation | Metric helpers | Paired bootstrap reports, weighted sampling correction, slice/failure suite |
| RL | Unexecuted recipe | Pinned SkyRL contract test, smoke run, restart test, full 9B run |
| Serving | API scaffold, Redis evidence adapter, prepare-once orchestration, per-stage latency | Trusted stream consumer, event idempotency, full deadlines, auth, durable audit sink |
| Deployment | Templates | Built images, IaC, staging environment, canary and rollback evidence |
| Monitoring | Metric definitions | Dashboards, alerts, delayed-label joins, response playbooks |

## Development rule from now on

Every implementation phase must name its upstream reference and pass four gates:

1. **Source gate:** exact repository, commit, license, and inspected path recorded.
2. **Contract gate:** input/output schema and Coinbase-known versus project-chosen
   behavior documented.
3. **Execution gate:** unit test, integration test, or cloud run produces an
   artifact; an unexecuted cell is labeled unvalidated.
4. **Production gate:** latency, failure behavior, observability, security, and
   rollback are tested for the layer being promoted.

The remaining online-state phase is a trusted stream consumer plus offline/online
parity and freshness tests against the Redis adapter. The RL layer should not be
called ready until the pinned SkyRL smoke run succeeds on the intended GPU
runtime.

