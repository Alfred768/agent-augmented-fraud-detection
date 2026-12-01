# Production guidebook: rules, transaction ML, and a Qwen3.5-9B fraud reviewer

This is a draft-to-production course for building the public shape of Coinbase's fraud-agent system with public data. It is written for a student who has trained models but has not owned a real transaction decision path.

The goal is not a notebook that reports one attractive score. The goal is a versioned decision system that can answer five questions for every transaction:

1. What evidence was available at decision time?
2. Which rules, model, router, prompt, and policy versions ran?
3. Why was the final action allowed or blocked?
4. How long did each stage take, and what happened on failure?
5. When the fraud outcome matures, can we evaluate and retrain without leakage?

Read `docs/coinbase-reproduction-contract.md` first. Coinbase published the architecture and selected measurements, not enough private detail for an identical implementation. In this guide, **Coinbase fact** means the blog says it; **project choice** means this repository supplies and validates it.

## 1. The system you are building

```text
authorization request
        |
        v
point-in-time online features ---- feature freshness/schema checks
        |
        v
deterministic hard rules --------- immediate block if a hard rule fires
        |
        v
traditional transaction model --- calibrated risk score
        |
        v
deterministic policy
   | allow      | review                           | block
   |            v                                  |
   |       Qwen3.5-9B reviewer                     |
   |       current event + prior history           |
   |       summaries + guidance + examples         |
   |            |                                  |
   |       RISK_LEVEL: 1..5                        |
   |            |                                  |
   +------ deterministic action mapping -----------+
                       |
                       v
           decision + immutable audit event
                       |
            delayed fraud/chargeback outcome
                       |
        monitoring, evaluation, retraining, rollback
```

The review router is not the fraud classifier and is not another LLM. It is ordinary, versioned policy code. Train the traditional model and the LLM reviewer separately. Combine them only after each component is frozen and evaluated. Joint end-to-end training would change the data distribution, obscure authority, and make rollback and audit much harder; it is not the architecture Coinbase described.

The upstream stack retains authority. A rule or the traditional model can block without invoking Qwen. Qwen can add a block to an upstream-approved transaction, but it cannot reverse an upstream block. The service, not the language model, owns the final action.

## 2. What “production” means in this repository

The following are required release gates, not optional polish:

| Gate | Evidence required |
|---|---|
| Point-in-time correctness | Leakage regression tests and label-availability audit |
| Data reproducibility | Immutable raw snapshot, canonical schema, checksums, split manifest |
| Upstream model | Calibrated model artifact, feature schema, threshold report, model card |
| Router | Versioned policy and routed-cohort manifest from out-of-fold scores |
| LLM benchmark | Frozen prompt/tokenizer/parser/decoding and base Qwen3.5-9B result |
| Post-training | Reproducible 9B GRPO run, diagnostics, selected LoRA adapter |
| End-to-end quality | Conditional and population metrics with uncertainty and slices |
| Reliability | Timeout, invalid-output, endpoint failure, stale-feature, and overload tests |
| Performance | Warm/cold latency and throughput at target concurrency |
| Deployment | Shadow, canary, rollback, monitoring, on-call runbook |
| Causal claim | Randomized online experiment; offline replay alone is not causal |

The built-in synthetic data is a test fixture. It helps prove that code, leakage tests, routing, reward, and deployment contracts work. It is not the final benchmark.

## 3. Phase 0 — Freeze the experiment contract

### 3.1 Write the primary question

Use one sentence before training:

> At a fixed legitimate-decline or precision constraint, does adding a post-trained Qwen3.5-9B review layer to the frozen upstream stack increase fraud recall or dollar-weighted recall on future transactions?

Choose one primary objective. Keep the others as guardrails. Otherwise it is easy to select whichever metric improved after seeing the test set.

### 3.2 Create the run manifest

Notebook `00_colab_setup.ipynb` establishes durable storage and captures environment metadata. Copy `docs/experiment-card.md` for every run. Record:

- data snapshot and label cutoff;
- temporal split boundaries and embargo;
- feature, rule, model, router, prompt, parser, and policy versions;
- model/tokenizer revisions and chat-template hash;
- seed and every optimizer/LoRA/GRPO parameter;
- hardware, framework commits, image digest, runtime, and cost;
- the metric and constraint used to select a checkpoint.

### 3.3 Close the test set

Put test IDs and their labels behind a separate path. Development code may produce prompts for test IDs only after the experiment card, threshold, prompt, parser, and checkpoint-selection rule are frozen. Opening test repeatedly converts it into validation data.

**Gate:** a fresh runtime can rebuild the same split manifest from the immutable snapshot.

## 4. Phase 1 — Build a transaction data product

### 4.1 The four times you must distinguish

A real fraud row can have several timestamps:

- `event_time`: customer attempted the transaction;
- `decision_time`: the prevention system responded;
- `settlement_time`: money movement settled;
- `label_available_time`: fraud outcome became usable for training.

Only evidence known by `decision_time` may enter inference. Only labels available by a training cutoff may enter training or label-derived features. Using eventual chargeback status for a decision made weeks earlier is leakage.

### 4.2 Canonical event example

```json
{
  "transaction_id": "tx_01J...",
  "event_time": "2026-01-15T19:22:10.482Z",
  "customer_id": "cust_hash_...",
  "terminal_id": "terminal_hash_...",
  "amount": 428.37,
  "currency": "USD",
  "merchant_category": "digital_goods",
  "channel": "web",
  "country": "US",
  "payment_method": "card",
  "destination_id": "dest_hash_...",
  "device_id": "device_hash_...",
  "is_fraud": 1,
  "label_available_time": "2026-02-03T14:10:00Z"
}
```

This repository's service schema is in `src/fraud_detection/serving/schemas.py`; the analytical contract is in `docs/data-contract.md`. In production, use stable pseudonymous IDs rather than sending raw identity or payment credentials to a model.

### 4.3 Main dataset and optional robustness datasets

The canonical course uses one fixed input: the labeled IEEE-CIS/Vesta snapshot
pinned in `configs/datasets/ieee_cis.yaml`. Its rows are anonymized real-world
e-commerce transactions, not simulator output. The two optional foundation
notebooks privately download, convert, and model that snapshot,
then freeze an upstream bundle. The default Agent track starts by verifying that
bundle in notebook 01; it does not ask the reader to choose a source, rename
columns, or retrain the traditional model.

After completing the canonical result, use PaySim only as a synthetic mobile-money
stress test, the Fraud Detection Handbook only as a teaching fixture, and BAF for
tabular drift/fairness tests. Each extension requires its own adapter and separate
run identity. It must not silently replace IEEE-CIS in the main scorecard.

None of these datasets is Coinbase Onramp data. The 30-day Handbook label delay
and static context fields are explicit project assumptions.

### 4.4 Ingestion checks

Fail the pipeline when:

- transaction IDs are duplicated;
- timestamps are missing, timezone-naive, or outside the declared snapshot;
- amount is negative or currency semantics are unknown;
- labels are not binary or maturity timestamps precede events;
- a join multiplies rows;
- source prevalence, counts, or amount totals differ unexpectedly from the manifest.

Quarantine malformed rows; do not silently coerce them. Produce a data-quality report with counts, prevalence, amount quantiles, missingness, entity cardinality, label-delay distribution, and day/week drift.

**Gate:** every model input has an owner, type, allowed range, source, freshness requirement, and point-in-time availability argument.

## 5. Phase 2 — Construct leakage-safe features

### 5.1 Feature families used by a real transaction model

Current-event features:

- log amount, currency, channel, country, merchant category, payment method;
- local hour/day if timezone is legitimately available;
- interactions such as amount-to-customer-normal ratio.

Customer velocity:

- prior count and sum in 10 minutes, 1 hour, 24 hours, and 7 days;
- prior mean/max amount and time since prior transaction;
- recent declines, new destination/country/device, distinct destinations.

Counterparty/device network:

- prior customer count per device or destination;
- entity degree and recent fan-in/fan-out;
- confirmed prior fraud rate using only matured labels.

System health:

- feature age, missing-source flags, cold-start flag, upstream dependency status.

### 5.2 Correct event-time algorithm

Process transactions ordered by `(event_time, transaction_id)`:

```python
for event in ordered_events:
    expire_old_state(event.event_time)
    release_labels_whose_available_time_has_arrived(event.event_time)
    features = read_state_before_current_event(event)
    emit(event.transaction_id, features)
    update_unlabeled_event_state(event)
```

Never update rolling state before emitting the current row. Store the feature-definition version and maximum source timestamp with the row.

### 5.3 Offline/online parity

The same logical definition must drive batch training and online inference. `src/fraud_detection/features/temporal.py` provides offline features; `src/fraud_detection/serving/features.py` implements the online request form. Add parity fixtures in which the same short event stream is fed through both and compared column by column.

The production-shaped service now reads bounded customer/terminal history from a Redis online-state adapter. Caller-supplied `related_history` remains available only for offline replay and local debugging; the Redis backend ignores it. An external event-stream consumer must populate the store after events become visible under the policy. Redis, its key design, retention, and timeouts are project substitutes because Coinbase did not disclose its state implementation.

### 5.4 Edge cases

Define behavior before training:

- new customer: zeros plus `is_cold_start=1`, not a fabricated global history;
- missing device/destination: explicit missing category and flag;
- late/out-of-order event: reject, recompute, or route to a named fallback policy;
- stale state: expose `feature_age_ms`; fail open/closed only through policy;
- burst of simultaneous requests: atomic or monotonic state updates;
- currency mismatch: convert with an event-time rate or build currency-specific models;
- extreme amount: cap only for model stability while retaining raw amount for rules and audit.

### 5.5 Leakage tests

- Appending a future transaction cannot change prior features.
- Changing current amount cannot change `prior_amount_mean`.
- The first event for an entity has zero prior count.
- Shuffling future labels cannot change earlier label-derived features.
- A label-derived feature changes only after `label_available_time`.
- Online and offline feature vectors match for golden streams.

**Gate:** all leakage and parity tests pass before any reported model score.

## 6. Phase 3 — Split time like deployment

Random row splitting is invalid for the primary result. Use:

```text
train ---- embargo ---- validation ---- embargo ---- test
```

The embargo should cover the label-maturation risk and near-boundary dependencies. At each training cutoff, exclude rows whose labels had not matured. Add:

- rolling time folds to estimate drift sensitivity;
- an unseen-customer slice;
- an out-of-domain or later-period slice;
- scenario slices such as account takeover, velocity, high amount, and cold start when labels allow.

Generate out-of-fold upstream scores for training-period rows. The LLM router and prompt dataset must never use in-sample scores from a model that trained on those rows.

**Gate:** the split manifest records exact time boundaries, counts, fraud/value prevalence, entities, label cutoff, and checksums.

## 7. Phase 4 — Build the traditional fraud stack

### 7.1 Rules first

Rules cover invariants and emergency controls: impossible amount, explicit deny lists, prohibited geographies/payment methods, and extreme velocity. Keep rules in versioned configuration. Each hit emits a stable reason code. Never hide a rule inside feature code.

### 7.2 Model ladder

Train these in order:

1. prevalence and rules-only baselines;
2. regularized logistic regression;
3. gradient-boosted trees;
4. optional sequence/graph models only after the tabular baseline is stable.

The production substitute in this project is a calibrated gradient-boosted model. Coinbase did not disclose its upstream model type, so do not claim it used this algorithm.

### 7.3 A defensible starting configuration

These are **project starting values**, not Coinbase parameters:

| Parameter | Starting value | Tune/verify |
|---|---:|---|
| Objective | binary log loss | maintain probability ranking/calibration |
| Trees / iterations | 500 | early stopping on chronological validation |
| Learning rate | 0.03 | 0.01–0.10 |
| Max leaves | 31 | 15–127 |
| Min samples per leaf | 100 | scale with data volume |
| Row subsample | 0.8 | 0.6–1.0 |
| Column subsample | 0.8 | 0.6–1.0 |
| L2 regularization | 1.0 | log-scale search |
| Class treatment | weights or sampling on train only | compare; never balance test |
| Calibration | isotonic when enough data; otherwise sigmoid | fit on separate chronological calibration window |

Use LightGBM or CatBoost for a large public experiment; the repository's `HistGradientBoosting` implementation is a dependency-light baseline and service-contract fixture.

### 7.4 Metrics that matter

Report:

- PR-AUC/average precision;
- precision, recall, and F1 at the chosen operating point;
- dollar-weighted recall `sum(amount of caught fraud) / sum(amount of all fraud)`;
- legitimate transaction and value decline rates;
- recall at fixed precision, alert rate, or false-positive constraint;
- Brier score and reliability curve;
- cost under a declared fraud-loss, false-decline, review, and inference cost model.

Accuracy and ROC-AUC alone are not decision metrics for rare fraud.

### 7.5 Threshold selection

Keep scoring and policy separate. A common policy has three regions:

```text
score < review_low                 ALLOW
review_low <= score < block_high  REVIEW if budget/triggers permit
score >= block_high               BLOCK
```

Search thresholds on validation data subject to constraints such as maximum legitimate-value decline and maximum review share. Freeze them before test. A threshold changed after deployment is a new policy release even if the weights are unchanged.

### 7.6 Production artifact

Save one immutable bundle:

- preprocessing and calibrated estimator;
- ordered feature names, dtypes, defaults, and acceptable ranges;
- training/snapshot/split identifiers;
- validation scorecard and thresholds;
- library versions, artifact hash, and model card;
- compatibility version expected by the online service.

### 7.7 Latency target

Coinbase did not publish upstream-model latency. This project sets a **project SLO** of P99 ≤ 50 ms for feature assembly, rules, and traditional inference inside the risk service at target load, with a non-reviewed end-to-end target ≤ 75 ms. Measure rather than assume it. Feature retrieval usually dominates a small tree model.

**Gate:** the calibrated tree model beats rules/logistic baselines at a fixed operational constraint and passes feature parity, schema, and latency tests.

## 8. Phase 5 — Implement selective review routing

The router answers “is this eligible for additional contextual review?” It does not learn the fraud label in the first production version.

Inputs may include:

- the calibrated upstream score band;
- named rule/behavior triggers;
- amount and value-at-risk;
- cold-start or novel-destination flags;
- feature/prompt availability;
- current review capacity and latency budget.

It must not include eventual labels, analyst outcomes unavailable at decision time, or Qwen's response. A simple policy is auditable:

```python
if hard_rule_block or score >= block_high:
    return BLOCK
if review_low <= score < block_high or high_value_or_velocity_trigger:
    return REVIEW
return ALLOW
```

Apply the frozen router to out-of-fold scores to build LLM training rows. Apply the same version to validation/test scores. Save routed IDs, reason codes, and population totals.

### 8.1 Capacity and distribution

Calculate the review cohort's:

- transaction, fraud, and fraud-value coverage;
- prevalence versus the full population;
- prompt-length distribution;
- hourly peak throughput;
- demographic/geographic/product slices when legally and ethically appropriate.

An LLM with high precision on a heavily enriched routed cohort may have little population impact. Always recombine decisions at the end.

**Gate:** the router fits the review budget, captures enough fraud/value to matter, and is frozen before comparing LLMs.

## 9. Phase 6 — Build the contextual reviewer dataset

### 9.1 Evidence supplied to Qwen

For each routed current transaction, construct:

1. fixed review guidance;
2. calibration examples selected without test leakage;
3. the current transaction;
4. strictly prior transactions in chronological order;
5. deterministic summaries such as recent counts, amounts, and novelty;
6. the exact output contract.

Coinbase reports a prompt of roughly 7,000 input tokens in its initial system. This project targets that scale. Tokenize with the exact Qwen tokenizer and chat template; character estimates are only a serving guardrail.

The current transaction must never appear in its own history. Each request is stateless and includes fresh evidence; do not create a continuing conversation across transactions.

### 9.2 Privacy and prompt safety

Remove raw names, emails, full payment details, secrets, and unnecessary identifiers. Treat merchant strings and user-supplied fields as untrusted data, not instructions. Put evidence into structured serialization and keep policy in the system message. Truncate deterministically, preserving summaries and the most recent events, then version the truncation rule.

### 9.3 Output and authority

The project contract is exactly:

```text
RISK_LEVEL: 4
```

No JSON, Markdown, rationale, tool call, or extra line is accepted on the payment path. The application parses levels 1–5 and maps the frozen threshold (initially 4–5) to an added block. The model never calls a payment API.

### 9.4 Benchmark files

Store prompt text/messages separately from metadata:

- `transaction_id`, split, label, amount, customer grouping key;
- upstream score and route reason;
- prompt version/hash and exact token count;
- model response, parsed risk, tokens, latency, error/retry data.

Never put `is_fraud`, future outcome text, or label-derived post-event evidence into the messages.

**Gate:** fixed IDs produce byte-identical messages; token counts are within the served context limit; labels cannot be found in prompt fields; current-event exclusion tests pass.

### 9.5 Prompt engineering is a model change, not weight training

For one frozen base-model revision and one frozen routed validation cohort,
compare versioned prompt systems in increasing order of context:

1. current transaction only;
2. current transaction plus strictly prior history and fraud guidance;
3. the complete five-input reviewer with engineered summaries and calibration examples;
4. an improved complete prompt with clearer sequence checks, counterevidence,
   ambiguity calibration, and instructions to treat transaction fields as untrusted data.

Measure paired risk-level transitions as well as conditional and full-population
metrics. Keep decoding, parser, risk threshold, invalid-output fallback, and
router fixed. This identifies behavioral changes caused by inference-time
instructions/evidence rather than by new weights.

Do not promote a prompt because its prose appears better. Require its exact
tokenized artifact to pass label/future leakage checks, parse success, token
budget, legitimate-value-decline, and the predeclared population objective.
Write the chosen prompt version and source hashes to the experiment card.

## 10. Phase 7 — Evaluate base Qwen3.5-9B before training

Use `Qwen/Qwen3.5-9B` at a pinned revision with the documented chat template. The primary benchmark uses deterministic decoding and the same prompt/parser/action mapping that will be used after training.

Qwen3.5 enables thinking output by default. This application explicitly sets `enable_thinking=False` through the chat-template arguments because the payment path accepts one short classification line. Record that setting in the benchmark manifest; changing it creates a different model/prompt system.

Measure:

- conditional precision, recall, F1, dollar-weighted recall on routed rows;
- parse success and risk-level distribution;
- token count and P50/P95/P99 model and end-to-end latency;
- performance by prompt length, upstream score, amount, cold start, time, and scenario;
- full-population decisions after recombining non-routed upstream outcomes.

Coinbase's private offline benchmark contained 16,140 transactions, 7,293 users, 813 matured fraud cases, and nine pre-rollout weeks, with legitimate traffic sampled. That is a fact about their benchmark, not a target dataset shape for this public reproduction. Preserve natural prevalence in the public test or use correct sampling weights.

Coinbase reported its post-trained model above Opus 4.5 by 7.5 precision, 12 recall, 9.6 F1, and 35.4 dollar-weighted-recall percentage points in that private replay. Those are reference results, not values to copy into this project's scorecard or targets that public data must reproduce.

Run notebook 03's prompt ablations on validation only and freeze the winning
prompt before post-training comparisons. If the selected prompt clears the
declared population-quality lift and operational guardrails, stop: additional
quality-driven post-training is not required. Post-training can still be tested
for a separately declared cost, latency, privacy, self-hosting, or ownership
objective.

Then run notebook 04. It materializes the project-owned public benchmark:
label-separated validation/test cohorts, hashes for the data/router/prompt,
an exact metric dictionary, guardrails, paired customer-bootstrap settings,
and an auditable one-time test-access rule. The complete contract is in
[`docs/benchmark-protocol.md`](benchmark-protocol.md). Do not start checkpoint
promotion with only an informal list of metrics.

**Gate:** a complete base-9B scorecard exists before any LoRA adapter is selected.

## 11. Phase 8 — Supervised fine-tuning as an explicit ablation

Coinbase's published Part 3 canonical recipe describes RLVR/GRPO/LoRA; it does not say that SFT was a required preceding stage. This course includes SFT because it is an important comparison, not because it is secretly inserted into the Coinbase recipe.

### 11.1 Training rows

Use identical input messages and map matured outcomes to an explicit target policy, for example:

```text
legitimate -> RISK_LEVEL: 1
fraud      -> RISK_LEVEL: 5
```

This teaches binary extremes and must be documented. A graded 1–5 target requires defensible severity labels or a declared mapping; do not fabricate expert risk scores.

### 11.2 Starting SFT configuration

Project defaults for a 9B LoRA ablation:

| Parameter | Starting value |
|---|---:|
| Base | Qwen3.5-9B pinned revision |
| Precision | BF16 where supported |
| LoRA rank / alpha | 16 / 32 |
| LoRA dropout | 0.05 |
| Targets | attention and MLP linear modules, verified against current architecture |
| Learning rate | 2e-5 |
| Epochs | 1–3 with validation checkpoints |
| Effective batch | 64 prompts via micro-batch + accumulation |
| Max sequence | aligned with the frozen prompt/context policy |
| Loss | completion tokens only |

These are not Coinbase values. Tune on validation and retain at least three seeds for a serious comparison. Sampling/weights may balance training, but validation/test remain at their evaluation distribution.

### 11.3 Selection

Training loss is diagnostic. Select on the predeclared validation objective plus guardrails for legitimate declines, parse validity, output collapse, and latency. Save adapter and unmerged base reference. The main comparison is base 9B versus SFT 9B with identical inference.

**Gate:** SFT is labeled `ablation`, evaluated fully, and never substituted for the canonical base-to-GRPO run.

## 12. Phase 9 — Canonical Qwen3.5-9B RLVR with GRPO

### 12.1 Published setup versus project parameters

Coinbase published: Qwen3.5-9B; deterministic outcome/format rewards; GRPO; LoRA; SkyRL on Anyscale; Megatron backend; vLLM rollouts; custom fraud environment; one RTX PRO 6000 96GB; training cost under $100.

It did not publish the exact reward equation, LoRA rank, learning rate, group size, KL coefficient, batch size, steps, or seed. `skyrl_recipe/run_grpo.sh` supplies versioned starting choices, which you must call project parameters.

### 12.2 One-step environment

For prompt `x`, model response `y`, label `z`, and deterministic policy `a(y)`:

```text
parse y
if invalid: format penalty and invalid diagnostic
else map risk level to allow/block
compare action with matured outcome
return class-balanced correctness reward + format reward
```

A project starting reward is:

```text
valid correct fraud block:       +w_fraud
valid correct legitimate allow:  +w_legit
valid wrong decision:            negative corresponding class weight
invalid response:                -1 plus format diagnostic
```

Set weights from the training population or use balanced prompt sampling so the model cannot earn a high reward by always allowing. Keep amount-weighted reward as a separate ablation; Coinbase reported dollar-weighted recall as an evaluation metric, not necessarily as its reward.

### 12.3 Why GRPO needs diverse rollouts

GRPO compares several completions for the same prompt. If every completion receives the same reward, the within-group advantage is zero and that example gives no preference signal. Track:

- group reward variance and zero-variance group rate;
- fraud and legitimate accuracy separately;
- invalid-format rate;
- risk-level distribution and entropy;
- KL divergence from reference policy;
- response length, rollout throughput, GPU utilization, memory, and cost.

If variance collapses, inspect task difficulty, rollout temperature, group size, reward resolution, and policy saturation. Do not merely increase steps.

### 12.4 Canonical launch sequence

In a clean 96GB environment:

```bash
git clone <this-repository>
cd agent-augmented-fraud-detection
git clone https://github.com/NovaSky-AI/SkyRL.git external/SkyRL
cd external/SkyRL
# checkout the exact commit recorded in the run manifest
uv sync --extra megatron
cd ../..
python -m skyrl_recipe.prepare_dataset \
  --input /path/to/frozen_review_prompts.jsonl \
  --output /path/to/skyrl_data
MODEL_ID=Qwen/Qwen3.5-9B \
DATA_DIR=/path/to/skyrl_data \
OUTPUT_DIR=/path/to/durable/qwen3.5-9b-grpo \
bash skyrl_recipe/run_grpo.sh
```

Inspect the recipe against the pinned SkyRL configuration schema before launch; the framework evolves. Never run an unreviewed `main` branch and expect an old command to remain reproducible.

### 12.5 Checkpoint selection and merge

Evaluate periodic adapters on the frozen validation set using the same generator/parser. Select by the predeclared objective and guardrails, not final training reward. Retain base revision, adapter, optimizer/trainer state, resolved config, and metrics. Merge only the selected LoRA into a copy of the pinned base and hash the resulting checkpoint.

Run two separate scientific comparisons:

- canonical: base 9B → GRPO/LoRA;
- ablation: base 9B → SFT/LoRA and, if desired, SFT → GRPO.

**Gate:** canonical post-trained 9B beats base 9B on the frozen validation objective without unacceptable false-positive, format, stability, or latency regressions.

## 13. Phase 10 — Frozen evaluation

Coinbase compared base Qwen, post-trained Qwen, and Claude Opus 4.5 under a fixed replay. If a closed-model API is available, include it as a reference, not as a different policy.

### 13.1 Required matrix

| System | What it isolates |
|---|---|
| Rules only | deterministic floor |
| Traditional model only | upstream ML value |
| Upstream + base Qwen3.5-9B | contextual base-model value |
| Upstream + SFT Qwen3.5-9B | supervised ablation |
| Upstream + GRPO Qwen3.5-9B | canonical open post-training result |
| Optional upstream + closed model | reference under identical prompts/policy |

### 13.2 Two denominators

Report reviewer metrics on the routed cohort and decision metrics on the entire population. The population calculation is:

```text
upstream block -> block
upstream allow not routed -> allow
routed + valid Qwen level >= threshold -> block
routed + lower valid level -> allow
routed + failure -> declared fallback
```

Never present routed-cohort precision as system-wide precision.

### 13.3 Sampling and uncertainty

If legitimate rows were sampled, report the sampling design and use inverse-probability weights for population estimates. Fraud cases should be matured at the evaluation cutoff. Bootstrap by customer or time block, not independent rows, and report 95% intervals plus seed variability.

### 13.4 Robustness and safety suite

- future weeks and shifted prevalence;
- unseen customers/devices/destinations;
- missing, stale, truncated, reordered, and duplicated history;
- extreme amount, currency, geography, and prompt-length buckets;
- injected instruction-like merchant fields;
- malformed/verbose/empty model output;
- timeout, 429, 5xx, primary endpoint loss, and fallback loss;
- feature-store outage and model artifact mismatch;
- concurrency spike and queue buildup.

Generic instruction-following tests can detect broad regressions, but they do not prove fraud performance.

Run the pinned base and selected post-trained checkpoints through the separate panel in `docs/general-capability-evals.md`. Keep those results outside the fraud scorecard and apply predeclared regression limits.

**Gate:** one release candidate passes primary metric, guardrails, slices, reliability, and latency. The test set is evaluated once and the complete scorecard is archived.

## 14. Phase 11 — Production service behavior

The implementation in `src/fraud_detection/serving/` is a strict reference decision service.

### 14.1 Two request paths, not one blended architecture

The service exposes two independently measurable frameworks.

**Framework A — integrated state-first** (`POST /v1/risk/decide`):

1. Validate schema, timezone, and amount bounds.
2. Read bounded, strictly prior customer/terminal history for every request.
3. Prepare one immutable evidence snapshot and rolling-feature row.
4. Reuse that snapshot for hard rules and the traditional model.
5. Apply deterministic allow/review/block routing.
6. Reuse the same snapshot to build a bounded prompt only for review.
7. Call Qwen, parse the risk level, and apply deterministic policy.

**Framework B — post-route on-demand agent** (`POST /v1/risk/post-route/decide`):

1. The upstream fraud service runs its rules, model, and frozen router.
2. It sends the current transaction plus `upstream_action`, score, model version,
   policy version, and optional upstream latency—not customer history.
3. For `allow` or `block`, the agent service preserves that terminal action without
   reading state or invoking Qwen.
4. Only for `review`, the agent service reads strictly prior trusted history, prepares
   context once, adds frozen guidance and calibration examples, and calls Qwen.
5. The strict parser and deterministic policy convert `RISK_LEVEL: 1..5` into the
   final allow/block action.

Both paths return the framework identifier, evidence provenance, an audit-safe result,
and per-stage metrics. Both have batch endpoints. Batch review runs eligible calls
asynchronously and records failures independently; one failed review must not discard
successful reviews in the same batch. `POST /v1/risk/upstream/route` emulates the
existing fraud stack for a complete Framework B rehearsal; a real deployment replaces
that endpoint with its existing upstream service. `scripts/run_post_route_flow.py`
demonstrates the two-call handoff without concealing the boundary.

Because this repository has no external feature platform, the upstream emulator
reads Redis history to reconstruct the traditional-model features. If that request
is routed to review, the independently deployed agent contract reads context again.
This duplicate read is an honest cost of the emulator topology, not a Coinbase fact.
A production upstream service may instead supply its traditional model from an
existing low-latency feature store, but the measured architecture must say so.

### 14.2 Failure semantics

This project falls back to the upstream-approved action when Qwen fails, but blocks when trusted evidence cannot be loaded. Both are project policies, not Coinbase parameters. Measure allow, block, or manual-review alternatives before changing them. A circuit breaker should stop sending traffic when error/latency thresholds persist and should recover through controlled probes.

Every response records framework, decision, source, upstream score when available,
rule hits, risk level, model, upstream model/policy versions, agent prompt/policy
versions, enabled prompt-component manifest, elapsed stage times, retries,
tokens, and fallback reason. Logs must
exclude full prompts and sensitive raw history.

### 14.3 Latency budgets

Coinbase reported **end-to-end LLM-request latency** of 0.683 s P50 and 1.036 s P99, versus 1.515 s P50 and 3.312 s P99 for the comparison service. Coinbase did not report a complete payment-risk latency including history retrieval, rules, and traditional inference. This project separately targets the LLM request and the wider risk-service path; all targets in `configs/production.yaml` are project release gates, not Coinbase results or guaranteed outcomes.

Decompose Framework A:

```text
integrated_total = state read + evidence preparation + rules + tree inference
                 + routing + prompt construction + LLM request + parse/policy

caller_observed_total = request network + integrated_total + response network
```

Decompose Framework B:

```text
post_route_total = conditional state read + conditional evidence preparation
                 + conditional prompt construction + conditional LLM request
                 + parse/policy

combined_total = caller-reported upstream rules/model/routing latency
               + post_route_total
```

`post_route_total` is near-zero for upstream `allow` and `block` because the agent
harness is bypassed. Never compare it directly with Framework A's integrated total.
Use the caller-supplied `upstream_latency_ms` and response `combined_total_ms` only
when both clocks measure compatible boundaries; use a distributed trace for the
authoritative cross-service end-to-end number.

Measure server and client latency separately, warm and cold, at several concurrency levels. A fast single request says nothing about queueing under peak traffic.

## 15. Phase 12 — Deploy and load test

### 15.1 Local/server rehearsal

Build a pinned vLLM image and the risk-service image, set `VLLM_IMAGE`, provide the merged checkpoint, and start `deploy/docker-compose.yaml`. Use only synthetic requests in a developer environment. Then run `loadtest/locustfile.py` with stepped concurrency and export results. Use `LOADTEST_ENDPOINT` and the matching payload contract to test Framework A and Framework B separately; the exact commands are in `loadtest/README.md`.

### 15.2 Canonical cloud shape

`deploy/ray_serve/serve_config.yaml` defines:

- the merged Qwen checkpoint served by Ray Serve LLM/vLLM;
- an OpenAI-compatible endpoint;
- L40S GPU replicas;
- autoscaling from 2 to 8;
- the risk service as a separate application; and
- a private Redis-compatible evidence endpoint configured through secrets.

`deploy/anyscale/service.yaml` is the managed deployment template. Replace placeholders with immutable image digests, compute configuration, cloud, project, and artifact URI. Store model weights in controlled object storage and secrets in the platform secret manager.

Keep both endpoints private. Put the risk API behind workload identity or mTLS, authorization,
rate limits, request-size limits, and network policy; the vLLM route should be reachable only by
the orchestrator. The reference FastAPI app is an internal service and does not implement an
internet-facing identity layer.

### 15.3 Release progression

1. offline replay;
2. shadow traffic with no decision authority;
3. canary on a small eligible fraction;
4. ramp with automatic guardrails;
5. randomized treatment/control experiment;
6. full release only after matured outcomes and operational review.

Shadow evaluation verifies latency, context construction, parsing, and disagreement without customer impact. Canary tests failure behavior. Only the randomized experiment supports a causal claim about fraud loss and false declines.

### 15.4 Load-test acceptance

At target and burst concurrency, record:

- request and review throughput;
- total and stage P50/P95/P99;
- queue time and GPU utilization/memory;
- timeout, retry, fallback, invalid-output, and HTTP error rates;
- autoscaling reaction and cold-replica time;
- cost per 1,000 total transactions and per 1,000 reviews.

Fail the release if SLOs hold only by dropping reviews, if fallbacks exceed budget, or if the router overloads maximum capacity.

## 16. Phase 13 — Monitoring, outcomes, and retraining

### 16.1 Immediate telemetry

Monitor by release and route reason:

- traffic, allow/review/block shares;
- model-score and risk-level distributions;
- prompt length/truncation and token use;
- feature missingness/freshness/schema errors;
- P50/P95/P99, queue, timeout, retry, fallback, and parse validity;
- GPU saturation, replicas, and cost.

### 16.2 Delayed quality telemetry

After labels mature, monitor:

- precision, recall, F1, PR-AUC, and dollar recall;
- legitimate transaction/value decline;
- calibration and threshold performance;
- detection by scenario, product, geography, amount, and cold-start slice;
- treatment/control business outcomes with confidence intervals.

Join decisions to labels using immutable IDs and as-of logic. Quality dashboards for the newest days must show that labels are incomplete rather than treating unlabeled rows as legitimate.

### 16.3 Retraining triggers

Use a documented combination of schedule and triggers: enough newly matured fraud, statistically meaningful quality degradation, feature/score drift, new attack pattern, data-contract change, or policy change. Rebuild from immutable snapshots, replay challenger versus champion, repeat reliability/load tests, and use the same staged release.

Version weights, tokenizer, prompt, calibration examples, parser, reward, thresholds, router, rules, and features as one policy release. Rollback must restore the whole compatible bundle.

## 17. Incident and edge-case playbook

| Condition | Detection | Immediate action | Follow-up |
|---|---|---|---|
| Feature source stale | feature age/error budget | switch to declared reduced-feature or safe policy | repair source and replay missed decisions |
| Traditional artifact/schema mismatch | startup/readiness check | keep replica unready; retain prior release | rebuild compatible bundle |
| Qwen latency spike | P99/queue threshold | circuit break reviews to fallback; stop ramp | capacity/profile/prompt investigation |
| Invalid output spike | parser metric by release | fallback and rollback model/prompt | inspect tokenizer/template/checkpoint |
| Router volume spike | review-share/capacity | enforce versioned capacity guard | investigate upstream drift or attack |
| Fraud recall drop | matured-label monitor | freeze ramp, shadow challenger, possibly tighten policy | scenario analysis and retraining |
| False declines rise | treatment/complaint/value guardrail | rollback policy immediately | threshold/slice analysis |
| Prompt injection-like input | adversarial test/field monitor | structured escaping and strict parser; no tools | expand regression suite |
| Region/GPU outage | platform health | route to healthy region or upstream fallback | disaster-recovery review |

Run game days for endpoint loss, stale features, malformed outputs, and rollback. A runbook that has never been exercised is an assumption.

## 18. How to use the notebooks

| Notebook | Purpose | Production artifact |
|---|---|---|
| `00_colab_setup.ipynb` | environment, storage, run manifest | reproducibility manifest |
| `01_load_upstream_bundle.ipynb` | verify and install the frozen traditional stack | immutable upstream hand-off and hash |
| `02_review_routing_and_context.ipynb` | inspect routing and structured evidence | routed IDs and initial prompt dataset |
| `03_prompt_engineering.ipynb` | frozen-weight prompt ablations and promotion gate | selected prompt report and canonical prompt dataset |
| `04_freeze_benchmark.ipynb` | freeze cohort, prompt, policy, metrics, and test procedure | verified benchmark manifest and label-separated cohorts |
| `05_sft_dpo.ipynb` | base-9B benchmark plus optional independent SFT/DPO ablations | base scorecard and optional adapters |
| `06_rlvr_grpo.ipynb` | conditional base-9B GRPO/LoRA | selected adapter and merged checkpoint |
| `07_frozen_evaluation.ipynb` | one frozen test and population recombination | release scorecard |
| `optional/01_prepare_main_dataset.ipynb` | pinned source download and canonicalization | canonical Parquet and provenance manifest |
| `optional/02_traditional_fraud.ipynb` | features, temporal baseline, and router | frozen upstream bundle consumed by notebook 01 |

The notebooks are the teaching/control plane. Reusable logic belongs in `src/`, versioned settings in `configs/`, infrastructure in `deploy/`, and acceptance tests in `tests/` and `loadtest/`.

## 19. What a finished student project should demonstrate

A strong portfolio release contains:

- an architecture diagram and Coinbase fact/substitute table;
- a point-in-time data/feature contract and leakage test evidence;
- traditional baseline and calibrated threshold report;
- deterministic routing-capacity analysis;
- frozen base Qwen3.5-9B, SFT ablation, and GRPO comparisons;
- class/amount metrics, confidence intervals, drift and robustness slices;
- training manifest with hardware, wall time, actual cost, and checkpoint lineage;
- API/container/Ray Serve deployment and reproducible load-test report;
- dashboards, alert thresholds, incident runbooks, and rollback evidence;
- a limitations section that clearly says public data cannot reproduce Coinbase's private fraud result.

In an interview, be prepared to explain why random splitting leaks, why review precision differs from population precision, why the router is deterministic, why the LLM cannot reverse an upstream block, why labels are delayed, why SFT is an ablation, how GRPO obtains signal, and what happens during an LLM outage.

## 20. Interpretation rules

1. A tree model winning is a valid result. Architecture reproduction does not require the LLM to win on every public dataset.
2. Prompt variants share base weights/cohort/decoding/parser/policy; base, SFT,
   and GRPO then share the selected prompt as well as cohort/decoding/parser/policy.
3. Offline replay estimates model behavior, not causal business impact.
4. A sampled benchmark needs weighting before population claims.
5. Training reward is not the business metric.
6. A smaller model is not an exact Qwen3.5-9B reproduction.
7. Published Coinbase numbers are reference facts, not acceptance results you may copy into your scorecard.
8. Do not call undisclosed project defaults “Coinbase hyperparameters.”
9. Prefer a simpler component when it meets quality, latency, cost, and audit requirements.
10. No model is production-ready without failure behavior, monitoring, and rollback.

