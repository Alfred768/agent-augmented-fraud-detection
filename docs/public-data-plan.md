# Public-data plan

The main project dataset is no longer a reader choice. The canonical notebooks
use the complete Fraud Detection Handbook simulated stream pinned in
`configs/datasets/fraud_handbook.yaml`: 183 daily files, 1,754,155
transactions, and 14,681 fraud rows from 2018-04-01 through 2018-09-30.
The optional foundation notebooks download, canonicalize, model, and freeze it.
Mainline notebook 01 verifies that bundle; notebooks 02–07 consume the exact
installed artifacts without guessing source columns or retraining the upstream.

No public dataset reproduces Coinbase's private transaction stream, internal
summaries, review labels, delayed outcomes, or production costs. The other
datasets below are separate robustness extensions, not substitutes in the main
run.

## Recommended order

| Stage | Dataset | Best use | Important limitation |
|---|---|---|---|
| Canonical main run | [Fraud Detection Handbook simulator](https://fraud-detection-handbook.github.io/fraud-detection-handbook/) | Transaction sequences, customer/terminal histories, temporal validation | Simulated scenarios |
| Software unit tests only | This project's small synthetic generator | Validate isolated code contracts | Never a benchmark result |
| Mobile-money stress test | [PaySim paper](https://www.msc-les.org/proceedings/emss/2016/EMSS2016_249.pdf) | Sender/receiver history and fraud scenarios | Simulated and widely overused |
| Hard anonymized transaction test | [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) | Scale, missing data, drift, anonymized identifiers | Competition rules; time is relative; feature semantics are limited |
| Tabular drift/fairness test | [Bank Account Fraud suite](https://github.com/feedzai/bank-account-fraud) | Strong traditional benchmark, temporal dynamics, bias variants | Account applications, not transaction sequences; a weaker fit for contextual LLM review |

The LLM-agent reproduction uses the Handbook data because it has readable
transaction context and recurring entities. Use BAF only in a separate run to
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
10. Run the same leakage tests used by the synthetic pipeline.

## Dataset-specific starting mappings

### Fraud Detection Handbook

- `TRANSACTION_ID` → `transaction_id`
- `TX_DATETIME` → `event_time`
- `CUSTOMER_ID` → `customer_id`
- `TERMINAL_ID` → `terminal_id` and destination identity
- `TX_AMOUNT` → `amount`
- `TX_FRAUD` → `is_fraud`

The simulator includes customer and terminal fraud scenarios, which makes the prior-transaction
and terminal-history features meaningful. Add a declared label delay because immediate simulator
labels are not realistic authorization-time knowledge.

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

### IEEE-CIS

Join transaction and identity files on `TransactionID`. Use `TransactionDT` only as a relative
ordering variable. Candidate recurring-entity keys can be constructed from declared card/address
fields, but each construction is an assumption and must be stress-tested. Never infer that the
anonymized `V` columns have business meaning in an LLM prompt.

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

