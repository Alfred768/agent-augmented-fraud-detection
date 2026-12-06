# Contextual fraud benchmark protocol

This repository uses a **project-owned public benchmark**, not Coinbase's private
fraud benchmark. Coinbase's three-part series motivates the task and architecture,
but it does not publish the transactions, labels, sampling weights, prompts, or
complete scoring code needed to reproduce its numerical results.

The protocol is executable. Its machine-readable source is
[`configs/benchmarks/contextual_fraud_v1.yaml`](../configs/benchmarks/contextual_fraud_v1.yaml),
its implementation is
[`src/fraud_detection/evaluation/benchmark.py`](../src/fraud_detection/evaluation/benchmark.py),
and notebook 04 freezes an instance before checkpoint training or final testing.

## What question the benchmark answers

> On future transactions at natural prevalence, does a contextual Qwen reviewer
> increase the amount of fraud blocked by the frozen upstream system while staying
> within declared customer-harm, review-volume, format, and serving constraints?

This is a **selective-review benchmark**. It is not an ordinary balanced binary
classification benchmark. The unit is one payment transaction, but the reviewer
may inspect a bounded sequence of strictly prior events. The score that determines
promotion is calculated after all three routes are recombined:

```text
upstream block  -> final block
upstream allow  -> final allow
upstream review -> Qwen risk level -> deterministic allow/block policy
```

The LLM's accuracy on only the reviewed subset is reported for diagnosis. It is not
the primary deployment result.

## Data and task contract

The main dataset is the pinned labeled
[IEEE-CIS/Vesta competition snapshot](https://www.kaggle.com/competitions/ieee-fraud-detection/data),
described by its provider as anonymized real-world e-commerce transactions.
The optional foundation notebooks map native columns to the event schema, add
point-in-time features, create chronological windows with embargoes, fit the
traditional model, and freeze the router. Mainline notebook 01 verifies and
installs that immutable upstream bundle; later Agent experiments may not retune it.

For every reviewed event, the model-visible request contains:

1. the current transaction;
2. a bounded sequence of transactions with `history.event_time < current.event_time`;
3. engineered summaries calculated from that same prior sequence;
4. versioned fraud-review guidance; and
5. versioned calibration examples.

The current transaction is formatted separately and removed from the history. Fraud
labels, chargebacks, investigation outcomes, and future events remain evaluator-only.

IEEE-CIS is suitable for temporal methodology, reproducible feature building, and
the mechanics of contextual review. Its time origin and most business semantics
are masked, and the hashed entity composites are only proxies. A strong result is
evidence that the pipeline works on this historical declared task—not proof of
current Coinbase or other production performance.

## Frozen partitions

| Partition | Purpose | Choices allowed |
|---|---|---|
| Train / expanding OOF | Fit the upstream model and build LLM training examples | Model and reward fitting |
| Validation | Select router, prompt, parser policy, checkpoint, and thresholds | Yes |
| Test | One final estimate after every choice is frozen | No |

The canonical split is 60% train, 5% embargo, 15% validation, 5% embargo,
and 15% test in chronological order. Label maturity is enforced for fitting. Test
keeps its natural prevalence; class balancing is training-only.

The public test labels cannot be cryptographically hidden from the learner. The
repository therefore implements a procedural seal:

- the frozen `population.parquet` contains route inputs but no fraud label;
- validation and test labels are separate artifacts;
- the manifest shows validation outcome counts but suppresses test outcome counts;
- the scorer refuses test access unless `--unseal-test` is supplied;
- the first successful test score writes the benchmark-manifest hash and
  output-file hashes to `test_access_log.jsonl`; and
- a second test score is refused—changing the compared systems requires a new
  benchmark version.

Opening the Parquet manually defeats the procedure and invalidates the claimed holdout.

## Systems compared

| System | What changes | Required |
|---|---|---|
| `upstream_only` | Frozen upstream block decisions; review cases use the declared allow fallback | Yes; created by evaluator |
| `qwen_base_selected_prompt` | Adds unadapted Qwen3.5-9B with the validation-selected prompt | Yes |
| `qwen_grpo_selected_prompt` | Replaces only the base weights with the selected GRPO/LoRA checkpoint | Only if post-training was justified |
| `qwen_sft_selected_prompt` | Replaces only the base weights with the optional SFT adapter | Optional ablation |
| `qwen_dpo_selected_prompt` | Replaces only the base weights with the optional offline DPO adapter | Optional ablation |

Prompt experiments hold model weights fixed. Weight experiments hold prompt, review
IDs, parser, risk threshold, and invalid-output fallback fixed. Otherwise the
comparison does not isolate the effect of post-training.

## Metric dictionary

All decision-quality metrics below use the **full validation or test population**.

| Metric | Exact definition | Role |
|---|---|---|
| Dollar-weighted recall | blocked fraud amount / all fraud amount | Primary; maximize |
| F1 | harmonic mean of population precision and recall | Secondary; no negative lift allowed |
| Precision | blocked fraud transactions / all blocked transactions | Diagnostic |
| Recall | blocked fraud transactions / all fraud transactions | Diagnostic |
| Legitimate-value decline | blocked legitimate amount / all legitimate amount | Customer-harm guardrail |
| Review rate | upstream review rows / all rows | Capacity guardrail |
| Parse success | outputs matching exactly `RISK_LEVEL: [1-5]` / reviewed rows | Reliability guardrail |
| Token and latency percentiles | measured only on reviewed rows | Serving diagnostics |

The project-starting validation gates are:

- at least +0.01 absolute dollar-weighted-recall lift over `upstream_only`;
- no negative F1 lift;
- legitimate-value decline at or below 1%;
- review rate at or below 20%;
- parse success at or above 99.5%; and
- mean prompt length at or below 7,000 tokens.

These are declared project thresholds, not published Coinbase thresholds. Colab
latency is recorded but is not a production latency gate. A latency gate becomes
valid only after hardware, batching, concurrency, cold/warm status, and service
boundary are frozen.

## Uncertainty and robustness

The final report uses 1,000 paired bootstrap replicates grouped by customer. Each
replicate samples the same customers for all systems, preserving within-customer
correlation and producing a confidence interval for the primary-metric difference.
Row-wise resampling is not accepted.

The core scorecard must be supplemented with declared robustness panels:

- later time slices and unseen customers;
- missing, short, reordered, and corrupted history;
- amount shift;
- invalid-output fallback set to allow versus block; and
- current-only, summary-only, and full-context prompt ablations.

These panels diagnose failure modes. They do not replace the frozen natural-prevalence
test result.

## Freeze artifacts

Notebook 04 writes:

```text
artifacts/benchmark/contextual-fraud-review-v1/
  benchmark_manifest.json
  population.parquet
  labels_validation.parquet
  labels_test.parquet
  metric_contract.json
  verification_report.json
  test_access_log.jsonl          # appears only after test is opened
```

The manifest hashes the source dataset, predictions, split/router manifests, prompt
selection report, selected prompt, and generated benchmark artifacts. It also records
the selected prompt version, guidance/calibration hashes, immutable base-model revision,
cohort hashes, output parser, action threshold, and fallback.

Freeze from Colab after notebook 03:

```bash
python -m fraud_detection.cli freeze-benchmark \
  --spec configs/benchmarks/contextual_fraud_v1.yaml \
  --data "$DRIVE_ROOT/data/canonical/ieee-cis-vesta-v1.parquet" \
  --predictions "$DRIVE_ROOT/artifacts/traditional/public/review_predictions.parquet" \
  --split-manifest "$DRIVE_ROOT/artifacts/traditional/public/split_manifest.json" \
  --router-policy "$DRIVE_ROOT/artifacts/traditional/public/router_policy.json" \
  --upstream-artifact-manifest "$DRIVE_ROOT/artifacts/traditional/public/artifact_manifest.json" \
  --prompt-selection-report "$DRIVE_ROOT/reports/prompt-engineering-v3-validation.json" \
  --selected-prompt-manifest "$DRIVE_ROOT/data/processed/selected_prompt_manifest.json" \
  --output-dir "$DRIVE_ROOT/artifacts/benchmark/contextual-fraud-review-v1"
```

Verify at any later stage:

```bash
python -m fraud_detection.cli verify-benchmark \
  --benchmark-dir "$DRIVE_ROOT/artifacts/benchmark/contextual-fraud-review-v1"
```

Score validation while selecting a checkpoint:

```bash
python -m fraud_detection.cli score-benchmark \
  --benchmark-dir "$DRIVE_ROOT/artifacts/benchmark/contextual-fraud-review-v1" \
  --split validation \
  --system qwen_base_selected_prompt="$DRIVE_ROOT/artifacts/qwen-base/validation.parquet" \
  --system qwen_grpo_selected_prompt="$DRIVE_ROOT/artifacts/qwen-grpo/validation.parquet" \
  --output "$DRIVE_ROOT/reports/frozen_validation_scorecard.json"
```

Open test once, only after the experiment card and model artifacts are frozen:

```bash
python -m fraud_detection.cli score-benchmark \
  --benchmark-dir "$DRIVE_ROOT/artifacts/benchmark/contextual-fraud-review-v1" \
  --split test --unseal-test \
  --system qwen_base_selected_prompt="$DRIVE_ROOT/artifacts/qwen-base/test.parquet" \
  --system qwen_grpo_selected_prompt="$DRIVE_ROOT/artifacts/qwen-grpo/test.parquet" \
  --output "$DRIVE_ROOT/reports/frozen_test_scorecard.json"
```

## Relationship to other public benchmarks

[Amazon's Fraud Dataset Benchmark](https://github.com/amazon-science/fraud-dataset-benchmark)
is useful for standardized tabular dataset loading and model comparisons. The
[Bank Account Fraud dataset suite](https://github.com/feedzai/bank-account-fraud)
is useful for bias-aware account-opening fraud experiments, and
[FiFAR](https://github.com/feedzai/fifar-dataset) is useful for learning-to-defer
research. None directly tests this repository's sequence-aware, selectively routed,
structured-output LLM reviewer. They are transfer or robustness benchmarks, not a
replacement for this task-specific protocol.

## What constitutes a valid result

A result is valid only when:

1. benchmark verification passes immediately before scoring;
2. every reviewer output contains exactly one row for every frozen review ID;
3. all systems use the identical population, selected prompt, parser, and action policy;
4. the scorecard reports both conditional reviewer and full-population metrics;
5. the paired uncertainty interval is present;
6. every failed guardrail is shown rather than averaged away; and
7. test was opened only after validation choices were frozen.

There is no promised winner. A failed lift, a confidence interval crossing zero, or a
customer-harm guardrail violation means the LLM layer should not be promoted on the
evidence available.
