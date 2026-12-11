# BAF application-review experiment

## Research question

Can a fixed Qwen3.5-4B reviewer improve the decisions of a calibrated LightGBM on
low-confidence bank-account-opening applications, and how much do SFT and GRPO
change that result?

This is the repository's current main research experiment. It borrows the staged
idea of traditional model → selective LLM review → deterministic policy, but it is
not a Coinbase reproduction. The task is bank-account-application fraud, the data
is Feedzai BAF Base, the reviewer is 4B, and the post-training methods are
project-owned choices.

The complete decision history, failed hypotheses, fixes, and interview-ready
takeaways are recorded in the
[BAF experiment retrospective](baf-experiment-retrospective.md).

Authoritative dataset references:

- [Feedzai BAF repository](https://github.com/feedzai/bank-account-fraud)
- [BAF paper](https://arxiv.org/abs/2211.13358)
- [publisher datasheet](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf)
- [Kaggle distribution](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022)

The publisher datasheet states CC BY-NC-ND 4.0 in Q44 and its author statement.
Do not commit or redistribute raw or transformed rows. Confirm that the intended
research use satisfies the controlling terms; the code repository's Apache-2.0
license is not the dataset license.

## Frozen evidence contract

The prompt version is `baf-application-review-v1`. Only application values change.
The system instructions, semantic groups, public field names, missing-value rules,
output schema, and downstream policy stay fixed across Base, SFT, and GRPO.

The prompt contains:

- the calibrated upstream fraud probability as a prior, not a verdict;
- all 29 non-target, non-time, non-constant BAF Base decision fields;
- explicit semantic groups for applicant profile, identity consistency, tenure,
  contact validation, velocity, device/session behavior, financial request, and
  request context; and
- one exact output: `RISK_LEVEL: N`, where `N` is 1–5.

It deliberately contains no invented merchant, destination, payment-method,
device-ID, terminal history, customer history, few-shot demonstrations, target,
or month. Official `-1` sentinels are rendered as `MISSING` for the documented
tenure, session, and device-email fields. Negative intended-balance values are
also rendered as `MISSING`, as specified by the publisher datasheet.

The deterministic action policy is:

- upstream `allow` → allow;
- upstream `block` → block;
- upstream `review` plus LLM level 5 → block; and
- upstream `review` plus level 1–4 or invalid output → allow.

## Temporal and routing protocol

| Purpose | BAF month(s) |
|---|---:|
| forward OOF stability measurement and review training | 2–5 |
| final LightGBM fit | 0–4 |
| probability calibration | 5 |
| model and threshold/router selection | 6 |
| one-time sealed evaluation | 7 |

The completed month-6 model ablation compared five cost-controlled LightGBM
candidates after measuring forward-chaining OOF stability on months 2–5. The matched
balanced raw/engineered comparison found lower fraud coverage, average precision,
and ROC-AUC for the engineered candidate. The raw 29-field
`balanced_reference_raw_frozen` model is therefore frozen as the upstream champion; the
main configuration no longer repeats the failed candidates. The leakage-safe feature
engineering implementation remains available as an experimental ablation, but it is
not part of the frozen main model. Month 7 remains sealed.

The LightGBM decision threshold maximizes fraud recall subject to at most 0.5%
legitimate-application decline on the selection data. Applications at or above that
threshold are terminal blocks. The 30% immediately below the threshold by logit
margin are routed to review; the remainder are allowed. The router is deterministic;
it is not a random sample. Reserving only 0.5% for upstream blocks leaves the LLM up
to the remaining 0.5 percentage points under the final 1% decline gate.

Notebook 02 reports a two-dimensional routing frontier for 10%, 15%, 20%, 25%, and
30% review capacity under 0.5% and 1% upstream legitimate-decline budgets. It also
shows composite-FNR scenarios for 80%, 90%, and perfect reviewer recall. The frozen
primary point is 30% review capacity with the 0.5% upstream budget. On month 6 this
point directly allows 10.07% of fraud, exposes 73.31% of fraud to the reviewer, and
blocks 16.62% upstream. Raising the upstream budget to 1% improves the direct-allow
floor by only 0.34 percentage points at 30% review while consuming all of the final
1% legitimate-decline budget, so it is retained only as sensitivity analysis.

`train_oof` review rows are the only fine-tuning rows. They are class-balanced for
SFT and GRPO training before prompt rendering, so the approximately 160,000-row
review pool is not sent wholesale through training or generation. Validation and
test preserve natural prevalence. Base, SFT, and GRPO inference runs only on rows
whose frozen upstream action is `review`; upstream `allow` and `block` rows never
become LLM prompts.

## Systems compared

1. `upstream_only`: calibrated LightGBM and its selected threshold.
2. `base`: frozen Qwen3.5-4B on the fixed prompt.
3. `sft`: independent QLoRA SFT from the frozen base model; legitimate targets map
   to level 1 and fraud targets map to level 5.
4. `grpo`: independent QLoRA GRPO from the same frozen base model, with +1 correct,
   -1 false negative, -4 false positive, and -5 invalid-format reward.

SFT and GRPO do not initialize from each other. This isolates each method's
incremental effect and avoids a sequential-training confound.

## Metrics and gates

Report on the complete population, not just reviewed rows:

- precision, recall, and F1;
- legitimate application decline rate;
- overall block rate and review rate;
- reviewer ROC-AUC and average precision inside the review cohort;
- exact parse success; and
- prompt tokens and inference latency from the raw outputs.

The final promotion guardrails are legitimate application decline ≤1% and parse
success ≥99.5%. The upstream router has its stricter 0.5% sub-budget; the LLM may
consume only the remaining final-policy budget. Among systems satisfying both final
guardrails, recall is the primary selection metric.
A system that fails is still a valid experimental result; do not repair the prompt
after observing validation without declaring a new experiment.

## Semantic-profile diagnostic after the v1 Base result

The completed v1 Base run remains an immutable negative baseline. Before spending GPU
time on SFT or GRPO, notebook `03a_white_box_diagnostic.ipynb` runs a separate bounded
diagnostic over 100 real validation-review applications: 50 fraud and 50 legitimate,
with 10 of each class sampled from every upstream-score quintile. This balanced sample
is for failure analysis only and is not a natural-prevalence performance estimate.

The publisher describes `payment_type`, `employment_status`, and `housing_status`
values as anonymized categories. The diagnostic must therefore never claim that codes
such as `BA` or `CA` have a literal real-world meaning. Instead it supplies field
definitions plus frequency, smoothed fraud rate, lift, percentile, and quantile-bin
context fitted only on `train_oof` review rows. Validation labels remain outside every
model-visible message.

The diagnostic records three distinct surfaces: the generated risk level, normalized
relative likelihood across the five exact risk-level completions, and a structured
model-generated audit explanation. The explanation is not treated as faithful hidden
reasoning. Ten hard cases also receive group ablations and train-reference value
replacements so explanation claims can be compared with input sensitivity.

Full semantic-profile v2 validation inference is guarded by an explicit
`APPROVE_FULL_RUN = True` switch. Approval writes a separate manifest and artifact
tree; it never overwrites v1. Notebooks 04 and 05 remain paused until that review is
complete and a prompt version is explicitly selected.

## Cost-aware runtime plan

| Stage | First choice | Escalation rule |
|---|---|---|
| data, LightGBM, routing | CPU | none |
| Base/SFT/GRPO inference | T4, 4-bit NF4, FP16 compute, batch size 16 after smoke | Reduce to 8 only after smoke OOM; use L4 only for measured throughput benefit |
| SFT QLoRA | L4 | T4 is supported but slower |
| GRPO QLoRA smoke/full | L4 | A100 only after L4 OOM or lower projected total cost |

Base, SFT, and GRPO final inference must use the same GPU class, quantization,
prompt file, decoding, and output policy. The model revision, prompt hashes, adapter
hashes, and repository commit are persisted with artifacts.

Inference writes a durable JSONL checkpoint to Drive every 64 rows and prints rows,
percentage, throughput, ETA, and GPU allocated/reserved/peak memory. Restarting the
same frozen model/revision/prompt/adapter/batch command validates the saved prefix and
continues at the next row. SFT and full GRPO training likewise resume from their
latest Trainer checkpoint; GRPO smoke checkpoints are isolated from the full run.

## Run order

Each notebook starts from a fresh Colab runtime and reloads durable artifacts from
Google Drive:

1. [`01_prepare_baf.ipynb`](../notebooks/baf/01_prepare_baf.ipynb)
2. [`02_upstream_and_router.ipynb`](../notebooks/baf/02_upstream_and_router.ipynb)
3. [`03_fixed_prompt_and_base.ipynb`](../notebooks/baf/03_fixed_prompt_and_base.ipynb)
4. [`03a_white_box_diagnostic.ipynb`](../notebooks/baf/03a_white_box_diagnostic.ipynb)
5. [`04_sft.ipynb`](../notebooks/baf/04_sft.ipynb), only after diagnostic approval
6. [`05_grpo.ipynb`](../notebooks/baf/05_grpo.ipynb), only after diagnostic approval
7. [`06_frozen_evaluation.ipynb`](../notebooks/baf/06_frozen_evaluation.ipynb)

Because the router changed from 10% to 30%, notebook 02 must be rerun before
notebook 03. Prompt datasets, inference checkpoints, and reports produced for the
old 10% review cohort are incompatible and must not be reused; the new cohort hash
is part of the experiment contract. Notebooks 03–06 write the frozen experiment to
`baf/runs/baf-v1-r30-b005/` on Drive, so historical artifacts are preserved rather
than overwritten.

The notebooks are generated by
[`scripts/build_baf_notebooks.py`](../scripts/build_baf_notebooks.py). Edit the
builder and regenerate them rather than hand-editing six copies of shared setup.

Local verification covers schemas, prompt invariants, reward/policy consistency,
CLI compilation, notebook JSON/code-cell syntax, and unit tests. Full BAF training
and GPU inference remain unverified until run against the one-million-row dataset
on Colab; do not describe those results as completed before their artifacts exist.
