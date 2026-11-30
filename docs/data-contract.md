# Canonical transaction data contract

The main learning path has one source dataset: the Fraud Detection Handbook
snapshot pinned in `configs/datasets/fraud_handbook.yaml`. Optional notebook
`optional/01_prepare_main_dataset.ipynb` performs and audits the only
native-to-canonical conversion. Mainline notebook 01 verifies the frozen upstream
bundle, and notebooks 02–07 consume the installed artifact. Readers do not
manually rename columns.

This schema remains an interface for optional later robustness datasets, but
each additional source requires a separate adapter, manifest, and run identity.
Preserve original source files separately so every transformation is auditable.

## Required columns

| Column | Type | Meaning |
|---|---|---|
| `transaction_id` | string | Stable unique transaction identifier |
| `event_time` | UTC timestamp | Time at which the decision would have been made |
| `customer_id` | string | Customer, card, account, or defensible pseudonymous entity |
| `terminal_id` | string | Merchant, counterparty, terminal, or destination identifier |
| `amount` | float | Non-negative transaction amount in a documented unit |
| `is_fraud` | integer | Matured binary outcome: 1 fraud, 0 legitimate |
| `label_available_time` | UTC timestamp | Earliest time the fraud label could have been known |

## Recommended context columns

| Column | Type | Example |
|---|---|---|
| `merchant_category` | string | `electronics` |
| `channel` | string | `card_not_present` |
| `country` | string | `US` |
| `currency` | string | `USD` |

For the canonical Handbook snapshot, unavailable context is explicit rather
than guessed: `merchant_category=simulated_terminal`,
`channel=simulated_card`, `country=ZZ`, and `currency=SIM`.

## Non-negotiable rules

1. A feature for transaction `t` may use only information available before `event_time[t]`.
2. The current transaction must not appear in its own history or historical aggregates.
3. Fraud labels may be used for training only when `label_available_time <= training_cutoff`.
4. Post-authorization balances, chargeback fields, investigation outcomes, and cancellation fields
   must be excluded from online features.
5. Identifiers must be hashed or otherwise de-identified before sending prompts to any external
   model provider.
6. Amount units and any currency conversion policy must be recorded in the experiment card.

## Dataset-specific notes

- **Fraud Detection Handbook (canonical main dataset):** OPTIONAL 01 maps its
  pinned 183-day native snapshot directly and adds a declared 30-day label delay;
  mainline notebook 01 only verifies and installs the frozen result.
- **PaySim:** treat `nameOrig` as the primary entity and inspect all balance fields for leakage.
  `isFraud`, not `isFlaggedFraud`, is the target.
- **IEEE-CIS:** `TransactionDT` is an offset rather than a real timestamp. Document how pseudo-entity
  keys are constructed from anonymized card/address/device fields and test those keys for leakage.

