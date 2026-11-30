# Coinbase fraud-agent reproduction contract

The objective of this project is to reproduce the complete **published system shape** and operate a
production-grade substitute where Coinbase did not disclose implementation details. It is not
possible to produce a byte-for-byte copy of Coinbase's private system from the blog series alone.

Every important design choice in this repository is classified as one of:

- **Published fact** — explicitly stated by Coinbase.
- **Required substitute** — necessary because proprietary data or code is unavailable.
- **Project choice** — an operational parameter that must be validated and may be changed.

## Published facts that define the canonical track

| Area | Published fact |
|---|---|
| Product | Onramp guest-checkout payment fraud review |
| Layering | Existing ML model and rules screen first; the LLM is an additional downstream reviewer |
| Authority | The LLM can block an otherwise allowed transaction; it cannot reverse an upstream block |
| Routing | LLM review is selective to balance fraud coverage, cost, and latency |
| Context | Current transaction, recent ordered history, historical summaries, review guidance, and calibration examples |
| History correctness | Current transaction is removed from its own history |
| State | Each request supplies fresh evidence; the model does not maintain a conversation across transactions |
| Output | Compact risk-level classification; application code parses it and applies policy |
| Initial model | Claude Opus in the original online experiment |
| Initial prompt scale | Roughly 7,000 input tokens |
| Initial latency | Approximately 1.5 seconds P50 |
| Reliability | Asynchronous eligible reviews, per-call failure collection, limited retries, configurable fallback model |
| Observability | Decision, risk level, model, elapsed time, retry count, and token usage |
| Online experiment | 50% treatment; treatment added the LLM to the same upstream stack |
| Reported online outcome | Treatment had 30% fewer fraudulent transactions and 22% less fraud value; estimated savings were about 3× inference cost |
| Offline benchmark | 16,140 transactions, 7,293 users, 813 matured fraud cases, nine pre-rollout weeks; legitimate traffic sampled |
| Detection metrics | Precision, recall, F1, and dollar-weighted recall |
| Open model | Qwen3.5-9B |
| Post-training | RLVR with deterministic historical-outcome reward and response-format checks |
| RL algorithm | GRPO |
| Parameter-efficient update | LoRA |
| Training stack | SkyRL on Anyscale, Megatron backend, vLLM rollouts, custom fraud environment |
| Training hardware | One NVIDIA RTX PRO 6000 96GB GPU |
| Reported training cost | Under USD 100 |
| Serving | Merged LoRA checkpoint, Ray Serve LLM, vLLM, OpenAI-compatible API |
| Serving hardware | L40S GPUs, autoscaling from 2 to 8 replicas |
| Reported Qwen latency | 0.683 seconds P50 and 1.036 seconds P99 end-to-end LLM-request latency |
| Reported offline post-training lift | Versus Opus 4.5 in Coinbase's replay: +7.5 precision, +12 recall, +9.6 F1, and +35.4 dollar-weighted recall percentage points |
| Lifecycle | Version weights, prompts, and policy together; monitor quality and latency; maintain rollback |

Sources: Coinbase's [Part 1](https://www.coinbase.com/blog/part-one-how-coinbase-built-evaluated-and-post-trained-a-fraud-agent),
[Part 2](https://www.coinbase.com/blog/part-two-owning-intelligence-series), and
[Part 3](https://www.coinbase.com/blog/part-three-owning-intelligence-series).

## Material details Coinbase did not publish

The blog series does not disclose:

- raw or derived transaction fields;
- the type, features, training procedure, calibration, or latency of the existing ML model;
- fraud rules or selective-routing logic;
- label-maturation definitions;
- exact prompt and calibration examples;
- risk-level-to-block threshold;
- the training-time response format;
- the exact deterministic reward equation or class-balancing method;
- train/validation split sizes for post-training;
- LoRA rank, target modules, learning rate, batch size, GRPO group size, KL coefficient, epochs,
  checkpoint rule, or random seeds;
- Ray Serve autoscaling targets, timeouts, retry counts, or fallback behavior;
- online history/state-store technology, retrieval latency, cache strategy, and freshness policy;
- complete payment-risk latency outside the reported LLM-request boundary;
- infrastructure cost other than the reported training total.

These fields must never be described as “Coinbase parameters” in this repository.

## The two serving frameworks in this repository

Coinbase's public layering—existing ML/rules followed by selective contextual
review—does not disclose where online history is fetched or which service owns
feature preparation. This repository therefore keeps two testable alternatives
instead of presenting one guess as Coinbase's private topology:

| Framework | Contract | State timing | What it tests |
|---|---|---|---|
| A: integrated state-first | `/v1/risk/decide` | Every request, before local rules/model/router | A single integrated risk-service implementation |
| B: post-route agent | `/v1/risk/post-route/decide` | Only after an upstream `review` action | The explicit existing-stack → selective-agent boundary |

Framework B is closer to the ordering visible in Coinbase's public narrative,
but its Redis lookup, request schema, service split, and failure policy remain
project choices. Neither framework may be called Coinbase's exact private online
architecture. Train and freeze shared components once, then compare both serving
arrangements on identical chronological replay rows and traffic mixes.

## Production substitutes used here

| Missing detail | Reproducible substitute | Classification |
|---|---|---|
| Private Onramp data | Public sequential fraud data normalized to one event contract | Required substitute |
| Existing ML model | Calibrated gradient-boosted trees behind a model interface | Project choice |
| Online transaction history | Bounded customer/terminal state in Redis, populated by a trusted event stream | Project choice aligned to supplied streaming history |
| Rules | Versioned deterministic velocity, amount, geography, and deny-list rules | Project choice |
| Label delay | Source delay when available; otherwise declared simulated maturation delay | Required substitute |
| Router | Frozen score band plus behavioral triggers and an explicit review budget | Project choice |
| Prompt | Versioned structured context targeting approximately 7,000 tokens | Project choice aligned to public scale |
| Output | Exact single line `RISK_LEVEL: N`, where N is 1–5 | Project choice based on Coinbase's public example |
| Decision mapping | Levels 4–5 add a block; invalid/timeout falls back to upstream decision | Project choice |
| Reward | Balanced binary correctness plus strict format validity; amount reward is an ablation | Project choice aligned to public description |
| GRPO parameters | Versioned experiment configuration selected on validation only | Project choice |
| Traditional-model SLO | P99 ≤ 50 ms inside the risk service under target load | Project SLO, not a Coinbase claim |
| LLM-request SLO | P50 ≤ 0.75 s and P99 ≤ 1.10 s after warm-up on the canonical serving profile | Project target informed by Coinbase's reported LLM-request result |
| Full risk-service SLO | Separate state-read, preparation, non-review, and review-path budgets in `configs/production.yaml` | Project target; Coinbase did not publish this boundary |

## Canonical and optional experiment tracks

### Canonical Coinbase-aligned track

1. Train and freeze the traditional model and rules.
2. Build a pre-intervention replay benchmark and frozen routed cohort.
3. Evaluate unadapted Qwen3.5-9B.
4. Run Qwen3.5-9B RLVR with GRPO and LoRA using SkyRL Megatron plus vLLM.
5. Merge the selected LoRA checkpoint.
6. Compare unadapted Qwen, post-trained Qwen, and a strong closed-model baseline if access permits.
7. Serve the merged Qwen checkpoint with Ray Serve LLM/vLLM on L40S, 2–8 replicas.
8. Shadow, canary, A/B test, monitor, and retain an immediate rollback.

### Educational ablations

- Logistic regression and tree-model ladder.
- Supervised fine-tuning before RLVR.
- Smaller Qwen models for parser/infrastructure debugging.
- Alternative rewards, histories, thresholds, and serving hardware.

These ablations are useful, but they are not the canonical reproduction and cannot replace its
Qwen3.5-9B result.

## Claim boundary

The project may claim that it reproduces Coinbase's published architecture and training/serving
stack using public data. It may not claim to reproduce Coinbase's fraud rates, private benchmark,
rules, prompts, exact model behavior, economics, or causal online results.

