# Frozen evaluation protocol

This narrative is implemented by the versioned
[contextual fraud benchmark protocol](benchmark-protocol.md), its
[machine-readable specification](../configs/benchmarks/contextual_fraud_v1.yaml),
and the benchmark freezer/verifier/scorer in
[`evaluation/benchmark.py`](../src/fraud_detection/evaluation/benchmark.py).

## Research question

On a fixed future time window, does contextual Qwen review improve transaction recall or
dollar-weighted recall over the traditional stack while satisfying declared false-positive,
legitimate-value-decline, review-volume, latency, and compute constraints?

## Systems to compare

1. rules only;
2. traditional model at a validation-selected threshold;
3. frozen router plus unadapted Qwen3.5-9B under each validation-only prompt
   ablation;
4. frozen router plus unadapted Qwen3.5-9B with the selected prompt;
5. frozen router plus Qwen3.5-9B RLVR/GRPO/LoRA with that same prompt
   (canonical only when post-training is justified);
6. frozen router plus LoRA SFT Qwen3.5-9B (supervised ablation);
7. optional SFT → GRPO Qwen3.5-9B ablation.

During prompt selection, every prompt receives identical transaction IDs and frozen
base-model weights. During weight comparison, every Qwen variant receives identical
transaction IDs and the selected prompt. The canonical evidence for Coinbase-aligned
post-training is the increment from system 4 to system 5. SFT and SFT → GRPO are useful causal
ablations, but Coinbase did not publish SFT as a required predecessor.

## Prompt-first experiment

Run prompt engineering before any quality-driven post-training. The controlled
validation sequence is current transaction only; history plus guidance; full history,
summary, guidance, and examples; improved versioned guidance/examples; and the v3 repair
variant with deterministic, label-matured `train_oof` examples plus the frozen upstream
router score. The v3 repair predeclares level 5 as the automatic-decline threshold. Freeze
the model revision, chat template, decoding, parser, router, action threshold, fallback,
and review IDs before reading its validation result.

A prompt candidate must pass parse-success, token, legitimate-value-decline, and
declared serving gates before its quality lift is considered. If the selected prompt
meets the predeclared population-level quality lift over the upstream-only system,
skip post-training whose sole objective is quality. Cost, latency, privacy, and model
ownership can still justify a separate distillation/post-training experiment, but they
must not be presented as evidence that the prompt failed.

## Data partitions

- Fit feature transforms and the upstream model only on matured training labels.
- Route LLM training examples with expanding-window out-of-fold upstream predictions.
- Use validation to choose upstream thresholds, router parameters, prompt version, LLM checkpoint,
  risk-to-action mapping, and invalid-output fallback.
- Open test once after all of those choices are written to the experiment card.
- Keep test prevalence natural. Balanced sampling is training-only.

## Primary metrics

- Average precision (PR-AUC) for score ranking.
- Precision, recall, and F1 for a frozen action threshold.
- Dollar-weighted recall: blocked fraud amount divided by all fraud amount.
- Block rate, review rate, and legitimate-value decline rate.
- Brier score and reliability curve when interpreting upstream scores probabilistically.
- LLM parse success, risk-level distribution, latency percentiles, and token counts.

Always report conditional reviewer metrics and population metrics after recombining allow, review,
and block. Conditional precision is not the deployed pipeline's precision.

## Uncertainty

Use paired bootstrap resampling by customer when customer identity is meaningful; otherwise sample
whole time blocks. Recompute both systems on the same resampled groups and report the distribution
of their difference. Use at least 1,000 replicates for the final report. Row-wise bootstrap is too
optimistic when one entity contributes several correlated transactions.

## Robustness panels

- later time windows and changed prevalence;
- unseen customers/destinations;
- short, missing, reordered, and corrupted histories;
- amount, geography, and channel shifts;
- fraud/legitimate metrics separately;
- public dataset transfer;
- invalid-output fallback set to allow versus block;
- current transaction only versus summaries versus raw history plus summaries.

## General LLM regression benchmarks

Instruction following (for example IFEval) or broad knowledge/reasoning benchmarks may be run
before and after post-training to detect general capability regression. They do not establish fraud
quality and must remain a separate table from the fraud benchmark. A compact fraud reviewer is
allowed to specialize if the deployment only needs the frozen structured-output task.

## Decision rule

First decide on validation whether a prompt-only base model meets the preselected
primary-metric lift and every guardrail. If it does, freeze that system and skip
quality-driven post-training. If it does not, freeze the best valid prompt and measure
the incremental effect of weight updates with that prompt unchanged. Report a negative
result when neither clears the gate. Do not move prompts or thresholds after viewing
test to turn a negative comparison into a positive one.

