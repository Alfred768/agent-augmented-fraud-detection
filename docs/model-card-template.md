# Fraud policy release model card

## Identity

- Release ID:
- Owner and approver:
- Repository commit:
- Traditional artifact SHA-256:
- Qwen base revision:
- LoRA adapter / merged artifact SHA-256:
- Feature / rule / router / prompt / parser / policy versions:

## Intended use and authority

- Product and transaction population:
- Upstream allow/review/block authority:
- Reviewer authority and risk-level threshold:
- Timeout/invalid-output fallback:
- Prohibited uses:

## Data

- Source, license, snapshot, and checksum:
- Canonical schema and label definition:
- Label-maturation cutoff:
- Train/calibration/validation/embargo/test ranges:
- Sampling and weighting:
- Known population mismatch from Coinbase Onramp:

## Training

- Traditional algorithm and parameters:
- Probability calibration:
- Qwen post-training method and resolved parameters:
- Hardware, framework commits, wall time, and actual cost:
- Seeds and checkpoint-selection rule:

## Evaluation

- Primary metric and operational constraint:
- Conditional routed-cohort metrics:
- Full-population fraud and legitimate-impact metrics:
- Confidence intervals and seed variability:
- Drift, unseen-entity, adversarial, and failure slices:
- Base 9B / SFT ablation / GRPO comparison:

## Performance and reliability

- Target traffic mix and concurrency:
- Warm/cold P50/P95/P99 by stage:
- Throughput, timeout, retry, fallback, and parse rates:
- GPU profile, replica range, and cost per 1,000 transactions/reviews:

## Deployment and monitoring

- Shadow/canary/A-B plan:
- Quality, data, latency, capacity, and cost alerts:
- Outcome-maturation window:
- Rollback release and last rollback test:
- Known limitations and open risks:

