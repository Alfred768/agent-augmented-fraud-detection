# Public-data plan

The main project dataset is no longer a reader choice. The canonical notebooks
use the labeled IEEE-CIS/Vesta training snapshot pinned in
`configs/datasets/ieee_cis.yaml`: 590,540 anonymized real-world e-commerce
train transactions and 20,663 fraud rows, plus 506,691 official unlabeled test
transactions retained for inference and drift inspection. The optional foundation
notebooks privately download and verify all four transaction/identity files,
canonicalize only labeled train rows, then model and freeze that labeled snapshot.
Mainline notebook 01 verifies that bundle; notebooks 02–07 consume the exact
installed artifacts without guessing source columns or retraining the upstream.

Real-world source does not mean production-equivalent. No public dataset reproduces Coinbase's private transaction stream, internal
summaries, review labels, delayed outcomes, or production costs. The other
datasets below are separate robustness extensions, not substitutes in the main
run.

## Recommended order

| Stage | Dataset | Best use | Important limitation |
|---|---|---|---|
| Canonical main run | [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) | Real-world anonymized e-commerce fraud at scale | Rules-gated access; relative time; masked semantics; historical distribution |
| Software unit tests only | This project's small synthetic generator | Validate isolated code contracts | Never a benchmark result |
| Mobile-money stress test | [PaySim paper](https://www.msc-les.org/proceedings/emss/2016/EMSS2016_249.pdf) | Sender/receiver history and fraud scenarios | Simulated and widely overused |
| Legacy methodology fixture | [Fraud Detection Handbook simulator](https://fraud-detection-handbook.github.io/fraud-detection-handbook/) | Feature and temporal-validation teaching | Synthetic; never production evidence |
| Tabular drift/fairness test | [Bank Account Fraud suite](https://github.com/feedzai/bank-account-fraud) | Strong traditional benchmark, temporal dynamics, bias variants | Account applications, not transaction sequences; a weaker fit for contextual LLM review |

The LLM-agent reproduction uses IEEE-CIS because it supplies real transaction
outcomes, a temporal ordering, recurring masked-field entity proxies, and missing
identity/device context. Use BAF only in a separate run to
test whether the traditional-model and evaluation discipline generalize; do not
force an LLM onto it merely because it is available.

## Canonicalization checklist

For a new source, write one adapter that outputs the schema in `docs/data-contract.md` and nothing
else. Before modeling:

1. Save the raw archive unchanged and record its source URL, access terms, download date, and hash.
2. Map source columns to transaction, customer, destination/terminal, time, amount, and outcome.
3. Create a stable `transaction_id`; verify uniqueness.
4. Define `event_time`. If only an offset exists, keep it as a relative timeline and say so.
5. Define `label_available_time`. If the source lacks delay, run a declared delay simulation and a
   zero-delay sensitivity analysis.
6. List every post-outcome or target-derived field and remove it before feature construction.
7. Preserve natural class prevalence in validation and test.
8. Split by time before fitting imputers, encoders, scalers, samplers, or models.
9. Save row counts, fraud prevalence, entity overlap, and checksums in a split manifest.
10. Run the same leakage tests used by the canonical pipeline.

## Dataset-specific starting mappings

### IEEE-CIS/Vesta

- `TransactionID` → `transaction_id`
- declared pseudo-origin + `TransactionDT` seconds → relative `event_time`
- hashed `(card1, card2, card3, card5, card6, addr1)` → customer/card proxy
- hashed `(ProductCD, addr2, P_emaildomain, R_emaildomain)` → destination proxy
- `TransactionAmt` → `amount`
- `isFraud` → `is_fraud`

Join identity data on `TransactionID`. Do not infer business meaning for anonymous
fields or describe the pseudo-calendar as source dates. The 30-day label delay is
a declared sensitivity assumption because the public data does not disclose
outcome maturation time.

### PaySim

- `step` → relative `event_time` in hours
- stable row index → `transaction_id`
- `nameOrig` → `customer_id`
- `nameDest` → destination identity
- `amount` → `amount`
- `type` → transaction/channel category
- `isFraud` → `is_fraud`

Do not expose `isFlaggedFraud` to the learned model without a specific experiment: it represents a
pre-existing rule/policy and should normally be treated as an upstream rule signal or ablation.

### Fraud Detection Handbook (legacy)

Keep this simulator only for unit/integration exercises and methodology teaching.
Its outputs must never be mixed into the canonical real-world training run or used
to support a production-performance claim.

### BAF

Use `month` for temporal splitting and `fraud_bool` as outcome. Because the rows are account-opening
applications rather than a clean transaction sequence, start with CatBoost or gradient boosting.
BAF's variants are valuable for subgroup and drift robustness, but an invented application history
would not reproduce Coinbase's contextual reviewer.

## Minimum public-data report

Report traditional model results first, followed by reviewer-conditional and combined-policy
results. Include PR-AUC, precision, recall, F1, fraud-value recall when amounts exist, calibration,
alert/block volume, per-time-block uncertainty, unseen-entity results, and parse/latency metrics for
LLMs. Never compare a balanced training/evaluation subset directly with natural-prevalence test
precision.

