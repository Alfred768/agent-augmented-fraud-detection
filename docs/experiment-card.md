# Experiment card

Copy this file for every result that may be compared or reported.

## Identity

- Experiment ID:
- Date:
- Git commit:
- Owner:
- Purpose:

## Data

- Dataset and version/checksum:
- Population:
- Fraud-label definition:
- Label-maturation delay:
- Train period:
- Validation period:
- Test period:
- Embargo periods:
- Natural test prevalence:
- Sampling or weighting:
- Leakage checks completed:

## Upstream stack

- Rules version:
- Model type and parameters:
- Feature set version:
- Calibration method:
- Block threshold:
- Review-routing policy:

## LLM reviewer

- Model repository and exact revision:
- Tokenizer/chat-template revision:
- Prompt version:
- History length and token limit:
- Serving output contract:
- Adapter type and checkpoint:

## Training

- Training method: zero-shot / few-shot / SFT / GRPO / SFT+GRPO
- Training population:
- Class sampling or weights:
- LoRA configuration:
- Optimizer and learning rate:
- Rollouts per prompt:
- Reward definition:
- KL settings:
- Seeds:
- Hardware and software versions:

## Frozen evaluation

- Decision threshold:
- Precision / recall / F1:
- Average precision:
- Dollar-weighted recall:
- Recall at fixed precision or review rate:
- Expected business loss:
- P50 / P95 / P99 latency:
- Invalid-output rate:
- Bootstrap confidence intervals:

## Interpretation

- Comparison model:
- Main finding:
- Known limitations:
- Decision: continue / revise / stop

