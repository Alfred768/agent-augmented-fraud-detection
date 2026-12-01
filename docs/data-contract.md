# Canonical transaction data contract

The main learning path has one source dataset: the labeled IEEE-CIS/Vesta
snapshot pinned in `configs/datasets/ieee_cis.yaml`. The official competition
description identifies it as anonymized real-world e-commerce transactions.
Optional notebook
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

For the canonical IEEE-CIS snapshot, `ProductCD` becomes the declared product
category, masked card/device fields form the channel descriptor, `addr2` remains
an anonymous country proxy, and currency is explicitly `UNDISCLOSED`. These
values must not be presented as recovered business semantics.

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

- **IEEE-CIS/Vesta (canonical main dataset):** OPTIONAL 01 joins the labeled
  transaction and identity tables, retains the relative timeline, hashes declared
  masked-field composites into entity proxies, and adds an assumed 30-day label
  delay. It also retains the official test transaction/identity files privately as
  an unlabeled inference/drift snapshot; they never enter supervised training or
  labeled evaluation. Mainline notebook 01 only verifies and installs the frozen result.
- **PaySim:** treat `nameOrig` as the primary entity and inspect all balance fields for leakage.
  `isFraud`, not `isFlaggedFraud`, is the target.
- **Fraud Detection Handbook:** retained only as a legacy synthetic fixture and
  methodology reference; it is not the canonical training dataset.

