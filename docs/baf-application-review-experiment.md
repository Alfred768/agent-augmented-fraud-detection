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

Five cost-controlled LightGBM candidates are compared on month 6 after measuring
their forward-chaining OOF stability on months 2–5. Candidates within 0.25
percentage points of the best month-6 fraud coverage by `block` + `review` are
treated as operationally equivalent; average precision, OOF worst-month fraud
coverage, and ROC-AUC then break the tie. This prevents a few-case coverage
difference from overriding a materially stronger ranking model. Month 7 remains
sealed. The candidate set contains unweighted models plus the previous balanced
model as a reference.

The candidate set includes a matched raw/engineered ablation. Engineered inputs are
strictly row-local and available at application time: explicit missing-sentinel
indicators, application month for the documented temporal dynamics, address and bank
tenure ratios, short-versus-long velocity changes, financial-request ratios, contact
validity summaries, and low-cardinality categorical crosses. No target encoding,
label-derived aggregate, or future application is used. The original 29 fields remain
unchanged for the fixed LLM prompt; engineered features affect only the traditional
upstream model.

The LightGBM decision threshold maximizes fraud recall subject to at most 0.5%
legitimate-application decline on the selection data. Applications at or above that
threshold are terminal blocks. The 10% immediately below the threshold by logit
margin are routed to review; the remainder are allowed. The router is deterministic;
it is not a random sample. Reserving only 0.5% for upstream blocks leaves the LLM up
to the remaining 0.5 percentage points under the final 1% decline gate.

Notebook 02 also reports a diagnostic budget frontier from 0.25% through 1%. This
does not change the frozen 0.5% primary policy; it separates model-ranking limits
from the effect of tightening the legitimate-decline budget.

`train_oof` review rows are the only fine-tuning rows. They are class-balanced for
SFT and GRPO training. Validation and test preserve natural prevalence.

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

## Cost-aware runtime plan

| Stage | First choice | Escalation rule |
|---|---|---|
| data, LightGBM, routing | CPU | none |
| Base/SFT/GRPO inference | T4, 4-bit NF4, FP16 compute | L4 only for measured throughput benefit |
| SFT QLoRA | L4 | T4 is supported but slower |
| GRPO QLoRA smoke/full | L4 | A100 only after L4 OOM or lower projected total cost |

Base, SFT, and GRPO final inference must use the same GPU class, quantization,
prompt file, decoding, and output policy. The model revision, prompt hashes, adapter
hashes, and repository commit are persisted with artifacts.

## Run order

Each notebook starts from a fresh Colab runtime and reloads durable artifacts from
Google Drive:

1. [`01_prepare_baf.ipynb`](../notebooks/baf/01_prepare_baf.ipynb)
2. [`02_upstream_and_router.ipynb`](../notebooks/baf/02_upstream_and_router.ipynb)
3. [`03_fixed_prompt_and_base.ipynb`](../notebooks/baf/03_fixed_prompt_and_base.ipynb)
4. [`04_sft.ipynb`](../notebooks/baf/04_sft.ipynb)
5. [`05_grpo.ipynb`](../notebooks/baf/05_grpo.ipynb)
6. [`06_frozen_evaluation.ipynb`](../notebooks/baf/06_frozen_evaluation.ipynb)

The notebooks are generated by
[`scripts/build_baf_notebooks.py`](../scripts/build_baf_notebooks.py). Edit the
builder and regenerate them rather than hand-editing six copies of shared setup.

Local verification covers schemas, prompt invariants, reward/policy consistency,
CLI compilation, notebook JSON/code-cell syntax, and unit tests. Full BAF training
and GPU inference remain unverified until run against the one-million-row dataset
on Colab; do not describe those results as completed before their artifacts exist.
