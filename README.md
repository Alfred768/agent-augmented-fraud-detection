# Fraud Review Research: Traditional ML + Qwen

## Current main experiment — BAF account-opening review

The current research track uses Feedzai BAF Base to test a calibrated LightGBM
followed by selective Qwen3.5-4B review of the 30% applications immediately below
the upstream block threshold.
The completed v1 Base reviewer is retained as a negative baseline. A bounded
semantic-profile diagnostic now runs before any QLoRA SFT or GRPO so anonymized
BAF category codes are not assigned invented business meanings.

Start with the [BAF experiment contract](docs/baf-application-review-experiment.md)
and run the seven notebooks in [`notebooks/baf`](notebooks/baf). Notebook 03a has
an explicit manual gate; notebooks 04 and 05 stay paused until its review is
approved. This is an original
bank-account-application experiment inspired by a general staged-review pattern;
it is not presented as a Coinbase reproduction.

The older transaction-review course remains below as a separate legacy/reference
track. Its Qwen3.5-9B, contextual history, DPO, and SkyRL choices do not define the
BAF main experiment.

## Legacy/reference transaction-review track

This separate track is a guided, production-shaped reproduction of the public
architecture in Coinbase's three-part fraud-agent series. Its path starts
from a frozen traditional fraud stack and concentrates on deterministic review
routing, structured context, prompt engineering, a Qwen3.5-9B reviewer,
SFT/DPO comparisons, RLVR/GRPO when prompt-only quality is insufficient, frozen
evaluation, serving, and load testing. Rebuilding the traditional foundation is
kept as a complete optional track.

It is **under active construction**, not a finished Coinbase implementation.
Coinbase did not publish its data, rules, traditional model, prompts, routing
thresholds, reward code, or complete SkyRL configuration. Therefore:

- “Coinbase-aligned” means the public architecture and published model/hardware
  profile are reproduced;
- public data and project-owned policy are clearly labeled substitutes; and
- an experiment is complete only when its artifact and acceptance gates pass.

Read the [Coinbase reproduction contract](docs/coinbase-reproduction-contract.md)
before claiming that a result is “the Coinbase configuration.”

## Final production product

The finished product is a real-time payment decision service. Every transaction
first passes through rules and a traditional fraud model. Most transactions end
there; only the selected review cohort reaches Qwen. The application—not the
language model—owns the final allow/block action.

The repository supports two deployable runtime shapes. Both are shown without the
training notebooks, offline evaluation, or model-release workflow.

### Option A — integrated risk service

One service reads trusted state, builds features, runs rules and the traditional
model, routes the transaction, and invokes Qwen only when contextual review is
needed.

```mermaid
flowchart TB
  transaction["Payment transaction"] --> api["Integrated risk API"]
  state[("Trusted online state")] --> api
  api --> prepare["Prepare point-in-time evidence once"]
  prepare --> screen{"Rules + traditional model + router"}
  screen -->|"block"| block["BLOCK"]
  screen -->|"low risk"| allow["ALLOW"]
  screen -->|"review"| context["Build bounded review context"]
  context --> qwen["Selected Qwen3.5-9B<br/>base or post-trained; Ray/vLLM"]
  qwen --> policy["Strict parser + deterministic policy"]
  policy -->|"lower risk"| allow
  policy -->|"high risk"| block
  allow --> audit["Audit + metrics"]
  block --> audit
  audit --> outcomes["Delayed outcomes + monitoring"]
  audit -->|"eligible event after decision"| state
```

Production boundaries:

- Coinbase publicly describes the existing ML/rules layer, selective contextual
  review, Qwen3.5-9B, Ray Serve LLM/vLLM, L40S replicas, compact risk output,
  and application-owned decision policy.
- Coinbase does not disclose its online state technology. Redis and the trusted
  stream consumer are this project's replaceable production substitutes.
- The LLM never receives the future fraud label, never executes a payment
  action, and never overrides an upstream block.

Use `POST /v1/risk/decide` for this framework. Its `latency.total_ms` starts when
the integrated risk service receives the transaction and includes state lookup,
feature preparation, rules, traditional inference, routing, and any LLM review.

### Option B — post-route agent service

This is the clearer Coinbase-style product boundary: the existing ML/rules service
returns `allow`, `block`, or `review`. The separate agent service does no work for
terminal allow/block decisions. It retrieves the richer transaction history and
calls Qwen only after receiving `review`.

```mermaid
flowchart TB
  tx["Payment transaction"] --> upstream{"Existing rules + ML model + router"}
  features[("Online feature store")] --> upstream
  upstream -->|"block"| block["BLOCK"]
  upstream -->|"low risk"| allow["ALLOW"]
  upstream -->|"review"| agent["Post-route agent service"]
  history[("Recent transaction history")] --> agent
  guidance["Fraud guidance + calibration examples"] --> agent
  agent --> qwen["Selected Qwen3.5-9B<br/>base or post-trained; RISK_LEVEL: 1..5"]
  qwen --> policy{"Validate output + deterministic policy"}
  policy -->|"lower risk"| allow
  policy -->|"high risk"| block
  agent -.->|"LLM failure"| fallback["Preserve upstream allow"]
  fallback --> allow
  history -.->|"unavailable"| stateFailure["Evidence-failure policy"]
  stateFailure --> block
  allow --> audit["Decision audit + latency metrics"]
  block --> audit
  audit --> outcomes["Delayed outcomes + quality monitoring"]
```

Use `POST /v1/risk/post-route/decide` for this framework. Its request must carry
the upstream action, score, model version, and policy version, but it cannot carry
customer history. The agent service retrieves trusted evidence itself only for
`upstream_action=review`. For a self-contained rehearsal, this repository also
exposes `POST /v1/risk/upstream/route` as an emulator for the existing fraud stack;
production can replace that endpoint with its real upstream system.

The emulator uses this project's Redis-backed history to reproduce the traditional
features because no external production feature store exists in the repository.
Consequently, a fully reviewed emulator request performs one upstream state read
and a second, independently measured agent-context read. A real upstream stack may
instead use precomputed online features. Report whichever topology you actually run;
do not hide the extra emulator read from the latency comparison.

| Boundary | Option A: integrated service | Option B: post-route agent |
|---|---|---|
| Who runs rules/model/router? | This risk service | An upstream service |
| When does the agent read the raw sequence? | Before rules/model, for every request | After routing, only for `review` |
| Terminal allow/block | Produced locally | Preserved without state or LLM work |
| Review context | Reuses the already-prepared snapshot | Loaded and prepared on demand |
| Main endpoint | `/v1/risk/decide` | `/v1/risk/post-route/decide` |
| `latency.total_ms` begins | At integrated-service ingress | At post-route agent ingress |
| Whole-path comparison | Already inside `total_ms` | Supply `upstream_latency_ms`; read `combined_total_ms` |

Do not merge the two latency distributions. Option B can look faster simply
because its `total_ms` excludes upstream rules/model/routing. Prometheus metrics
carry a `framework` label, and the response identifies either
`integrated_state_first` or `post_route_agent`.

The exact private Coinbase boundary is not published. Option B is an explicit
testable interpretation of the public description that an existing fraud stack
selects cases for contextual review; it is not a claim about Coinbase's undisclosed
feature-store or service topology.

### What happens when a fraudulent transaction arrives

The system does not know the transaction is fraudulent at decision time. It uses
only the current event and strictly prior evidence. The true label arrives later
from a chargeback or investigation.

```mermaid
sequenceDiagram
  autonumber
  participant P as Payment / onramp
  participant U as Existing rules + ML + router
  participant A as Post-route agent harness
  participant S as Trusted evidence store
  participant Q as Selected Qwen
  participant D as Parser + deterministic policy
  participant O as Audit + delayed outcomes

  Note over P,O: The transaction is truly fraudulent, but that label is not known yet
  P->>U: Current transaction
  U->>U: Rules, score, and frozen routing policy

  alt Upstream block
    U-->>P: BLOCK
    U->>O: Record terminal upstream decision
  else Ordinary low-risk allow
    U-->>P: ALLOW (later a false negative)
    U->>O: Record terminal upstream decision
  else Selected for contextual review
    U->>A: action=review + transaction + score<br/>model/policy versions + upstream latency
    A->>S: Read bounded history strictly before event time
    S-->>A: Customer/terminal events + state version
    A->>A: Prepare context once and build bounded prompt
    A->>Q: Transaction + prior customer sequence<br/>summaries + guidance + calibration examples
    Q-->>A: RISK_LEVEL: 5
    A->>D: Parse level and apply frozen threshold
    D-->>P: BLOCK
    D->>O: Record agent decision, evidence provenance,<br/>versions, token use, and per-stage latency
  end

  Note over O: A chargeback/investigation later supplies the matured fraud outcome
  O->>O: Join outcome by immutable decision ID and score production decisions
```

To exercise Option B locally, seed the evidence store as documented in
[`loadtest/README.md`](loadtest/README.md), then send
[`loadtest/one_post_route_review.json`](loadtest/one_post_route_review.json) to
`/v1/risk/post-route/decide`. Change only `upstream_action` to verify that `allow`
and `block` skip both evidence retrieval and Qwen. The regression tests enforce
that boundary. To rehearse the entire two-service flow, including the upstream
router emulator, run:

```bash
python scripts/run_post_route_flow.py loadtest/one_request.json \
  --base-url http://localhost:8080
```

The script first calls `/v1/risk/upstream/route`. It stops immediately for a
terminal allow/block; for `review`, it forwards only the transaction and versioned
upstream result to the post-route agent endpoint. This is deliberately two calls so
the ownership and latency boundaries remain visible.

## How the project is organized

The default course now starts from a **frozen traditional fraud stack** and focuses
on the less common work: contextual review, prompt engineering, task-specific
evaluation, post-training, and production integration. Data preparation and
traditional-model training remain available as an optional foundation track.

Short notebook cells are intentional only when they call a complete, tested
implementation. The notebooks are the teaching and experiment-control layer;
reusable logic belongs in [`src/fraud_detection`](src/fraud_detection), the RL
environment in [`skyrl_recipe`](skyrl_recipe), serving configuration in
[`deploy`](deploy), and regression checks in [`tests`](tests).

For every notebook, inspect both the narrative and the linked source/configuration.
Notebook length is not proof of production quality. Reproducible artifacts, tests,
failure behavior, latency evidence, and rollback are the proof.

## Choose a learning track

### Default track — add a contextual Qwen reviewer

Use this track when your goal is to reproduce the Coinbase-style reviewer layer
without spending most of the course rebuilding a mature traditional baseline.

```mermaid
flowchart LR
  n00["00<br/>Colab setup"] --> n01["01<br/>Verify frozen upstream bundle"]
  n01 --> n02["02<br/>Routing + structured context"]
  n02 --> n03["03<br/>Prompt engineering"]
  n03 --> n04["04<br/>Freeze benchmark"]
  n04 --> n05["05<br/>Base + optional SFT/DPO"]
  n05 --> gate{"Does prompt-only<br/>still miss the gate?"}
  gate -->|"yes"| n06["06<br/>RLVR/GRPO"]
  gate -->|"no"| skip["Skip weight training"]
  n06 --> n07["07<br/>One frozen test"]
  skip --> n07
```

The order is deliberate:

1. freeze the upstream data/model/router boundary;
2. prove exactly what evidence reaches Qwen;
3. improve and select the prompt before changing weights;
4. freeze the benchmark before training or opening test;
5. establish the base result and run SFT/DPO only as declared ablations;
6. run RLVR/GRPO only when the prompt gate justifies it; and
7. open the final test exactly once.

### Optional track — rebuild the traditional foundation

Use this track when you specifically want to learn the source-data adapter,
point-in-time features, chronological validation, calibration, traditional model,
and routing policy.

```mermaid
flowchart LR
  o1["OPTIONAL 01<br/>Prepare IEEE-CIS/Vesta data"] --> o2["OPTIONAL 02<br/>Train model + router"]
  o2 --> bundle["Freeze ieee-cis-upstream-v1"]
  bundle --> main["Return to mainline notebook 01"]
```

- [OPTIONAL 01 — prepare the canonical dataset](notebooks/optional/01_prepare_main_dataset.ipynb)
- [OPTIONAL 02 — train and freeze the traditional stack](notebooks/optional/02_traditional_fraud.ipynb)

These notebooks are not deleted or simplified. They now produce the immutable
bundle consumed by the default course, so both tracks meet at the same artifact
contract.

## Running any notebook in Colab

1. Open any notebook directly; its first code cell clones or updates the repository at
   `/content/agent-augmented-fraud-detection` and installs the project in that session.
2. Use Google Drive for persistent hand-off artifacts; Colab's `/content` disk and
   Python variables are temporary and are never shared between notebooks.
3. Read the [Colab and remote-GPU guide](COLAB.md). Colab is the interface, not a
   promise that a free or single-GPU runtime can run the 9B GRPO experiment.
4. Keep separate runtimes for CPU preparation, Transformers/TRL experiments,
   SkyRL training, and Ray/vLLM serving.
5. Do not render final test prompts or open test labels before notebook 07.

Notebook 00 is an environment diagnostic and teaching notebook, not a source of
runtime state for later notebooks. You may close each Colab session after its
artifacts have been written to Drive; the next notebook starts from a fresh session
and reads the preceding stage's durable files from Drive.

## Frozen upstream dependency

The default track consumes the private `ieee-cis-upstream-v1`, defined by
[`configs/upstream/ieee_cis_v1.yaml`](configs/upstream/ieee_cis_v1.yaml).
It contains:

- the canonical IEEE-CIS/Vesta transaction snapshot and provenance;
- frozen out-of-fold/validation/test scores and `allow/review/block` routes;
- chronological split and router policies;
- upstream metrics and artifact manifests; and
- a bundle manifest with a SHA-256 digest for every required file.

The main track may inspect and verify this dependency, but it must not retune the
traditional model or router after prompt/model comparisons begin. A materially
different upstream stack requires a new bundle ID and a new benchmark version.

A public bundle URL is intentionally **not fabricated**. IEEE-CIS access and reuse
are governed by Kaggle's competition rules, so raw rows, canonical rows,
predictions, and the derived bundle remain private to the authorized user. Accept
the rules and run the two optional notebooks once, then keep the result at:

```text
/content/drive/MyDrive/fraud-detection-reproduction/
  upstream/ieee-cis-upstream-v1/
    upstream_bundle_manifest.json
    data/canonical/...
    artifacts/traditional/public/...
```

## Mainline notebook index

| Step | Open in Colab | Primary reference | Expected result | Continue only when |
|---|---|---|---|---|
| 00 | [Setup](notebooks/00_colab_setup.ipynb) | [Colab guide](COLAB.md) | Environment/run manifest on Drive | package import and Drive write pass |
| 01 | [Load upstream bundle](notebooks/01_load_upstream_bundle.ipynb) | [bundle contract](configs/upstream/ieee_cis_v1.yaml) | verified canonical data, scores, routes, and policies | every hash and route/split contract passes |
| 02 | [Routing and context](notebooks/02_review_routing_and_context.ipynb) | [Coinbase Part 1](https://www.coinbase.com/blog/part-one-how-coinbase-built-evaluated-and-post-trained-a-fraud-agent) | routed cohort and label-free structured prompts | IDs match router; history is strictly prior; no label leaks |
| 03 | [Prompt engineering](notebooks/03_prompt_engineering.ipynb) | [prompt implementation](src/fraud_detection/serving/prompt.py) | prompt ablations, selection report, frozen prompt dataset | one variant passes gates or a documented repair/train decision exists |
| 04 | [Freeze benchmark](notebooks/04_freeze_benchmark.ipynb) | [benchmark protocol](docs/benchmark-protocol.md) | hashed cohorts, metric contract, sealed test labels | verification passes and test remains sealed |
| 05 | [Base, SFT, DPO](notebooks/05_sft_dpo.ipynb) | [TRL SFT](https://huggingface.co/docs/trl/sft_trainer) and [DPO](https://huggingface.co/docs/trl/dpo_trainer) | required base output; optional independent SFT/DPO adapters | complete validation scorecard; no test access |
| 06 | [RLVR/GRPO](notebooks/06_rlvr_grpo.ipynb) | [SkyRL](https://github.com/NovaSky-AI/SkyRL) and [Coinbase Part 3](https://www.coinbase.com/blog/part-three-owning-intelligence-series) | reward tests, selected LoRA checkpoint, validation comparison | run only when notebook 03 justified training and guardrails pass |
| 07 | [Frozen evaluation](notebooks/07_frozen_evaluation.ipynb) | [evaluation protocol](docs/evaluation-protocol.md) | one immutable full-population test scorecard | experiment card is frozen and test is opened once |

## What to do in each notebook

### 00 — environment and reproducibility

Run the setup, confirm Drive persistence, and save the repository revision and
package/runtime information. Expected result: an environment manifest that lets a
later run identify exactly what produced the artifacts.

### 01 — verify the existing fraud stack

Copy or build the frozen bundle, recompute every digest, validate the routing
contract, and install it into stable Drive paths. Expected result: no training—only
a verified hand-off boundary. If any file differs, stop instead of overwriting it.

### 02 — routing and structured context

Inspect which transactions are terminal `allow`, terminal `block`, or selected
for `review`. Build model-visible evidence from the current transaction, strictly
prior history, engineered summaries, fraud guidance, and calibration examples.
Expected result: one label-free prompt record for every reviewed training/validation
transaction, with leakage checks passing.

### 03 — prompt engineering before training

Run the same frozen Qwen3.5-9B revision on controlled prompt variants. Compare
population-level fraud/value metrics, parsing, token use, and latency on validation.
The v3 repair adds only label-matured `train_oof` calibration examples and the frozen
upstream router context; existing v0–v2 outputs remain reusable, so only the
`03_worker_full_context_v3.ipynb` GPU worker is new.
Expected result: either freeze a sufficient prompt and skip quality-driven training,
repair an invalid prompt, or record why post-training is justified.

### 04 — benchmark freeze

Freeze the exact cohort, selected prompt, parser, decision policy, metrics,
guardrails, uncertainty method, and one-time test rule. Expected result: a verified
benchmark manifest whose test label counts remain sealed.

### 05 — base model plus SFT/DPO ablations

Always save the unadapted 9B validation output first. SFT uses the correct completion
as a supervised target. DPO uses explicit chosen/rejected response pairs and an
independent LoRA adapter. They are comparisons, not prerequisites for GRPO and not
claims about Coinbase's private recipe. Expected result: one frozen validation
scorecard comparing only the systems actually run.

### 06 — RLVR/GRPO when justified

Test the deterministic reward, build prompt-only RL data from `train_oof`, sample
multiple responses per prompt, and update Qwen toward relatively higher-reward
outputs. Select checkpoints on validation only. Expected result: a selected adapter
that beats the same base/prompt comparator without violating format, customer-harm,
coverage, or latency guardrails.

### 07 — one final test

Freeze the experiment card, verify all hashes, generate the registered systems'
test outputs, and unseal the evaluator once. Expected result: an immutable
full-population scorecard with paired uncertainty and an access log. A second look
requires a new benchmark version.

## Colab runtime plan

| Work | Typical runtime | Notes |
|---|---|---|
| 00–02 and 04 | CPU/high-memory CPU | no model training |
| 03 prompt rendering | CPU | Qwen prompt comparison needs a GPU |
| 05 base/SFT/DPO | fresh GPU runtime | run full 9B experiments; small models are debug-only |
| 06 GRPO/SkyRL | multi-GPU or remote cluster controlled from Colab | single-GPU Colab is a plumbing rehearsal, not the published 4×L40S topology |
| 07 frozen inference | GPU or production endpoint | test labels remain in the evaluator |
| serving/load test | separate Ray/vLLM environment | report warm concurrency and per-stage latency |

## After notebook 07 — production simulation

The notebooks end at offline evidence. Continue with:

1. [deployment instructions](deploy/README.md) for the decision service and
   Ray Serve/vLLM reviewer;
2. [production configuration](configs/production.yaml) for evidence retrieval,
   timeouts, fallbacks, policy, and SLOs;
3. [load testing](loadtest/README.md) for warm P50/P95/P99, batching, throughput,
   timeout, and overload behavior;
4. the [production guidebook](docs/guidebook.md) for shadow, canary, delayed-label
   monitoring, rollback, and online experiments; and
5. the [general capability regression panel](docs/general-capability-evals.md)
   before and after post-training.

No local or Colab notebook run is itself a production deployment. Promotion also
requires trusted feature retrieval, authentication, privacy review, immutable audit
events, capacity planning, shadow/canary evidence, alerting, and a tested rollback.

## Full production gates

A release is not production-ready until all of these pass:

1. point-in-time data and feature leakage tests;
2. chronological and label-maturation validation;
3. calibrated upstream threshold and explicit review budget;
4. validation-selected frozen routed cohort and prompt version;
5. verified benchmark manifest, label-separated holdout, and audited test access;
6. base Qwen3.5-9B versus post-trained Qwen3.5-9B comparison;
7. conditional and full-population fraud/value metrics with confidence intervals;
8. shadow and canary deployment with fail-safe behavior;
9. warm-load P50/P95/P99 for state read, preparation, prompt construction, LLM,
   and total risk-service time, plus throughput, timeout, and fallback tests;
10. delayed-label monitoring and tested rollback; and
11. an online randomized experiment before claiming causal business impact.

## Source hierarchy and reuse policy

| Source | What it supplies | What it does not supply |
|---|---|---|
| [Coinbase Part 1](https://www.coinbase.com/blog/part-one-how-coinbase-built-evaluated-and-post-trained-a-fraud-agent) | Public architecture and build narrative | Private data, prompt, rules, thresholds, code |
| [Coinbase Part 2](https://www.coinbase.com/blog/part-two-owning-intelligence-series) | Evaluation narrative | Reproducible private benchmark |
| [Coinbase Part 3](https://www.coinbase.com/blog/part-three-owning-intelligence-series) | Post-training/serving narrative | Exact private GRPO recipe |
| [IEEE-CIS/Vesta data](https://www.kaggle.com/competitions/ieee-fraud-detection/data) | Canonical anonymized real-world e-commerce input | Current Coinbase traffic, disclosed field semantics, or deployment proof |
| [Pinned Handbook raw data](https://github.com/Fraud-Detection-Handbook/simulated-data-raw/tree/6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a) | Legacy synthetic pipeline fixture | Real fraud outcomes or production evidence |
| [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook/tree/81cf7d1714bb7b2f5b496407d9055d91dc68dc25) | Temporal fraud methodology and teaching benchmark | Feature store or live payment service |
| [Feast GCP fraud tutorial](https://github.com/feast-dev/feast-gcp-fraud-tutorial/tree/2555b40d63b54cd9468ce16c0afff8991ca97ca7) | Offline/online feature-store comparison | Licensed Coinbase implementation |
| [MLRun fraud demo](https://github.com/mlrun/demo-fraud/tree/d1294bd168d8a87ea314e1ffea14244609c0d57e) | Notebook-to-pipeline/serving organization | Coinbase model or policy |
| [SkyRL](https://github.com/NovaSky-AI/SkyRL/tree/a1e34dbf21003f66bd7921487fd47db6c154aba2) | Public GRPO, LoRA, Qwen, vLLM building blocks | Coinbase's exact one-GPU fraud recipe |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Canonical open checkpoint | Fraud adaptation or decision policy |

The authoritative commit, license, inspected paths, and reuse rule for each
reference are recorded in [references/upstreams.yaml](references/upstreams.yaml).

## Repository map

```text
configs/production.yaml        Evidence store, policy, prompt, timeout, and SLO configuration
configs/benchmarks/            Machine-readable task, metric, guardrail, and seal contract
configs/datasets/              Canonical dataset identity and native-column lock
configs/upstream/              Frozen traditional-stack artifact contract
configs/prompt/                Reviewer guidance and calibration examples
deploy/                        Container and Ray Serve/Anyscale templates
docs/benchmark-protocol.md     Cohort, systems, metric dictionary, and valid-result rules
docs/guidebook.md              Draft-to-production course and gates
docs/data-contract.md          Point-in-time transaction and label contract
docs/evaluation-protocol.md    Frozen comparisons, uncertainty, business metrics
docs/qwen4b-prompt-engineering-retrospective.md  V0-V3 history, failures, fixes, and interview review notes
loadtest/                      Concurrent production-path latency test
notebooks/                     Agent-first Colab control plane, in execution order
notebooks/optional/            Data preparation and traditional-model foundation track
references/upstreams.yaml      Pinned references, licenses, and reuse rules
scripts/                       Training, evaluation, and evidence-store utilities
skyrl_recipe/                  Qwen3.5-9B GRPO environment and launcher
src/fraud_detection/           Reusable offline and online implementation
tests/                         Leakage, parser, metric, and policy regressions
```
