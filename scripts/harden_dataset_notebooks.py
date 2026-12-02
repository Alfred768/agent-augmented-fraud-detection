"""Keep the Colab data path pinned to the real-world IEEE-CIS/Vesta dataset."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def _cell(notebook, cell_id: str):
    return next(cell for cell in notebook.cells if cell.get("id") == cell_id)


def _cell_containing(notebook, marker: str):
    return next(cell for cell in notebook.cells if marker in cell.source)


def harden_optional_ingestion(path: Path) -> None:
    notebook = nbf.read(path, as_version=4)
    _cell(notebook, "title").source = """# OPTIONAL 01 — Prepare the real-world IEEE-CIS/Vesta dataset

**Outcome:** privately download all four IEEE-CIS train/test transaction and
identity files, verify them, convert the labeled train rows into the project
schema, and save a canonical Parquet snapshot plus provenance manifest to Drive.

The rows came from Vesta's real-world e-commerce transactions, but the public data
is historical and anonymized. It is useful for realistic research; it is not a
substitute for retraining and validating on the production population where a
model will actually be deployed."""
    _cell(notebook, "run-contract").source = """## Source, access, and expected result

**Authority:** the official [IEEE-CIS competition page](https://www.kaggle.com/competitions/ieee-fraud-detection/overview)
describes the source as Vesta's real-world e-commerce transactions. Access is
subject to the [competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules).

Before running, join/accept the competition rules. This notebook supports the
existing Colab setup where secret `KAGGLE_KEY` contains the current `KGAT_...`
token, then maps it internally to `KAGGLE_API_TOKEN`; the official secret name
`KAGGLE_API_TOKEN` is also accepted. The notebook downloads the four train/test
transaction and identity files. It never publishes raw rows, the canonical
Parquet, or the frozen bundle.

**Expected result:** 590,540 labeled train transactions, 20,663 train fraud
labels, 506,691 unlabeled test transactions, and the private Drive files
`ieee-cis-vesta-v1.parquet` and `ieee-cis-vesta-v1.manifest.json`. The official
test labels are not public, so test rows are retained for inference and drift
inspection—not mixed into supervised training or labeled evaluation. Every row
count, exact byte size, and SHA-256 is checked against the pinned four-file
contract before output is accepted."""
    _cell(notebook, "goal").source = """## What this conversion does

`TransactionDT` is a relative offset, not a disclosed calendar timestamp. The
adapter applies a declared pseudo-origin only to preserve order and time gaps.
Masked card/address combinations are hashed into entity proxies; they are not
verified customer or merchant identities. A 30-day label delay is an explicit
modeling assumption rather than source truth."""
    _cell(notebook, "setup-heading").source = """## Setup

This Notebook is independently runnable in a fresh Colab session. It mounts Drive,
clones or updates the repository, installs the data dependency, and creates all
required directories."""

    setup = _cell(notebook, "setup").source
    setup = setup.replace("f'{PROJECT_ROOT}[dev]'", "f'{PROJECT_ROOT}[dev,data]'")
    setup = setup[: setup.index("import datetime as dt", setup.index("# --- Colab bootstrap: end ---"))] + '''import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

DATASET_CONFIG_PATH = PROJECT_ROOT / 'configs/datasets/ieee_cis.yaml'
dataset_config = yaml.safe_load(DATASET_CONFIG_PATH.read_text(encoding='utf-8'))
source_config = dataset_config['source']
canonical_config = dataset_config['canonicalization']
path_config = dataset_config['paths_relative_to_drive_root']
RAW_DIR = DRIVE_ROOT / path_config['raw_directory']
CANONICAL_PATH = DRIVE_ROOT / path_config['canonical_file']
MANIFEST_PATH = DRIVE_ROOT / path_config['manifest_file']
RAW_DIR.mkdir(parents=True, exist_ok=True)
CANONICAL_PATH.parent.mkdir(parents=True, exist_ok=True)
print('Dataset:', dataset_config['dataset_id'])
print('Private raw directory:', RAW_DIR)
print('Canonical output:', CANONICAL_PATH)
'''
    _cell(notebook, "setup").source = setup

    cleanup_tag = "legacy-handbook-cleanup"
    notebook.cells = [
        cell
        for cell in notebook.cells
        if cleanup_tag not in cell.metadata.get("tags", [])
    ]
    setup_index = next(
        index for index, cell in enumerate(notebook.cells) if cell.get("id") == "setup"
    )
    cleanup_markdown = nbf.v4.new_markdown_cell(
        """## Optional migration cleanup — remove the old Handbook snapshot

Run the next cell once if this Drive workspace previously ran the synthetic
Handbook version. It starts in preview mode. For OPTIONAL 01-only cleanup, delete
only the legacy source targets. Delete shared traditional artifacts only if they
were produced from the old Handbook data and you have not yet rebuilt them from
IEEE-CIS. Deletion is permanent in the mounted Drive path."""
    )
    cleanup_markdown["id"] = "3b37c638"
    cleanup_markdown.metadata["tags"] = [cleanup_tag]
    cleanup_code = nbf.v4.new_code_cell(
        '''import shutil

legacy_source_targets = [
    DRIVE_ROOT / 'data/raw/fraud-handbook',
    DRIVE_ROOT / 'data/canonical/fraud-handbook-v1.parquet',
    DRIVE_ROOT / 'data/canonical/fraud-handbook-v1.manifest.json',
    DRIVE_ROOT / 'upstream/fraud-handbook-upstream-v1',
]
shared_derived_targets = [
    DRIVE_ROOT / 'artifacts/traditional/public',
]

DELETE_LEGACY_SOURCE = False
DELETE_SHARED_TRADITIONAL_ARTIFACTS = False
CONFIRM_DELETE = ''  # Set to DELETE_LEGACY_HANDBOOK after reviewing the preview.

selected_targets = list(legacy_source_targets)
if DELETE_SHARED_TRADITIONAL_ARTIFACTS:
    selected_targets.extend(shared_derived_targets)

preview = []
for target in selected_targets:
    if target.is_dir():
        bytes_used = sum(path.stat().st_size for path in target.rglob('*') if path.is_file())
        kind = 'directory'
    elif target.is_file():
        bytes_used = target.stat().st_size
        kind = 'file'
    else:
        bytes_used = 0
        kind = 'missing'
    preview.append({'path': str(target), 'kind': kind, 'bytes': bytes_used})
display(pd.DataFrame(preview))

if DELETE_LEGACY_SOURCE or DELETE_SHARED_TRADITIONAL_ARTIFACTS:
    if CONFIRM_DELETE != 'DELETE_LEGACY_HANDBOOK':
        raise RuntimeError('Review the preview, then set the exact confirmation string.')
    deletion_targets = []
    if DELETE_LEGACY_SOURCE:
        deletion_targets.extend(legacy_source_targets)
    if DELETE_SHARED_TRADITIONAL_ARTIFACTS:
        deletion_targets.extend(shared_derived_targets)
    for target in deletion_targets:
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
        print('Removed' if not target.exists() else 'FAILED', target)
else:
    print('Preview only — nothing was deleted.')'''
    )
    cleanup_code["id"] = "59d10e2c"
    cleanup_code.metadata["tags"] = [cleanup_tag]
    notebook.cells[setup_index + 1 : setup_index + 1] = [cleanup_markdown, cleanup_code]

    _cell(notebook, "source-contract-heading").source = """## Step 1 — Inspect the frozen source contract

This checked-in configuration describes all four authorized Kaggle files and
documents their roles, transformations, and known limitations."""
    _cell(notebook, "inspect-config").source = """file_contracts = {
    **source_config['labeled_files'],
    **source_config['unlabeled_files'],
}
display(pd.DataFrame([
    {
        'file': name,
        'labeled': name in source_config['labeled_files'],
        **contract,
    }
    for name, contract in file_contracts.items()
]))
print(json.dumps({
    'dataset_id': dataset_config['dataset_id'],
    'source_kind': source_config['kind'],
    'contains_real_transactions': source_config['contains_real_transactions'],
    'provider': source_config['provider'],
    'redistribution_policy': source_config['redistribution_policy'],
    'limitations': source_config['limitations'],
}, indent=2))
assert source_config['contains_real_transactions'] is True"""
    _cell(notebook, "download-heading").source = """## Step 2 — Authenticate, download, and verify

The credentials are read from Colab Secrets and placed only in this runtime's
environment. If Kaggle returns 403, accept the competition rules in your browser
and retry. Existing verified files are reused. Missing or invalid files are
downloaded individually with the same `python -m kaggle.cli` command already
confirmed to work in this Colab environment."""
    _cell(notebook, "download-data").source = '''from google.colab import userdata


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, contract: dict) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    actual = {'bytes': path.stat().st_size, 'sha256': sha256_file(path)}
    expected_sha256 = contract.get('sha256')
    if actual['bytes'] != int(contract['bytes']):
        raise ValueError(f'File-size mismatch for {path.name}: {actual}')
    if expected_sha256 and actual['sha256'] != expected_sha256:
        raise ValueError(f'Integrity mismatch for {path.name}: {actual}')
    return actual


try:
    # This project intentionally supports the user's existing Colab secret name:
    # KAGGLE_KEY contains a current KGAT_ token, not a legacy API key.
    def read_secret(name: str) -> str | None:
        try:
            value = userdata.get(name)
        except Exception:
            return None
        return value.strip() if value and value.strip() else None


    kaggle_token = read_secret('KAGGLE_KEY') or read_secret('KAGGLE_API_TOKEN')
    if not kaggle_token or not kaggle_token.strip():
        raise ValueError('Kaggle API token is empty')
    os.environ.pop('KAGGLE_USERNAME', None)
    os.environ.pop('KAGGLE_KEY', None)
    os.environ['KAGGLE_API_TOKEN'] = kaggle_token
except Exception as exc:
    raise RuntimeError(
        'Add KAGGLE_KEY containing the KGAT_ token (or KAGGLE_API_TOKEN) to '
        'Colab Secrets, enable notebook access, and accept the competition rules.'
    ) from exc

for file_name, contract in file_contracts.items():
    destination = RAW_DIR / file_name
    try:
        verification = verify_file(destination, contract)
    except (FileNotFoundError, ValueError):
        archive = RAW_DIR / f'{file_name}.zip'
        if archive.exists():
            archive.unlink()
        result = subprocess.run(
            [
                sys.executable, '-m', 'kaggle.cli', 'competitions', 'download',
                '-c', source_config['competition'], '-f', file_name,
                '-p', str(RAW_DIR),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f'Kaggle download failed for {file_name}.\\n'
                f'STDOUT:\\n{result.stdout[-4000:]}\\n'
                f'STDERR:\\n{result.stderr[-4000:]}'
            )
        if not archive.exists():
            raise FileNotFoundError(
                f'Kaggle reported success but did not create {archive}. '
                f'STDOUT: {result.stdout[-2000:]}'
            )
        with zipfile.ZipFile(archive) as bundle:
            members_by_name = {Path(member).name: member for member in bundle.namelist()}
            if file_name not in members_by_name:
                raise ValueError(
                    f'Archive for {file_name} contains {sorted(members_by_name)}'
                )
            partial = destination.with_suffix(destination.suffix + '.part')
            if partial.exists():
                partial.unlink()
            with bundle.open(members_by_name[file_name]) as source, partial.open('wb') as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            partial.replace(destination)
        archive.unlink()
        verification = verify_file(destination, contract)
    print('Verified', file_name, verification)

raw_file_manifest = pd.DataFrame([
    {
        'file': name,
        'path': str(RAW_DIR / name),
        'labeled': name in source_config['labeled_files'],
        **verify_file(RAW_DIR / name, contract),
    }
    for name, contract in file_contracts.items()
])
display(raw_file_manifest)'''
    _cell(notebook, "native-load-heading").source = """## Step 3 — Load decision-time transaction features and validate the native tables

The train transaction table owns the label, amount, and expanded `card/addr/dist/C/D/V/M`
feature groups. Identity fields remain available for schema inspection, but undocumented
`id_*` and `DeviceInfo` fields are deliberately excluded from model features because
their real authorization-time availability is unknown. Exact counts and bounds are gates."""
    _cell(notebook, "load-native").source = '''decision_features = canonical_config['decision_time_features']


def expand_source_columns(spec: dict) -> tuple[list[str], list[str]]:
    numeric = list(spec['numeric_explicit'])
    for prefix, bounds in spec['numeric_ranges'].items():
        start, stop = (int(value) for value in bounds)
        numeric.extend(f'{prefix}{index}' for index in range(start, stop + 1))
    categorical = list(spec['categorical_explicit'])
    return numeric, categorical


numeric_source_columns, categorical_source_columns = expand_source_columns(
    decision_features
)
tx_columns = list(dict.fromkeys([
    *canonical_config['transaction_columns'],
    *numeric_source_columns,
    *categorical_source_columns,
]))
identity_columns = canonical_config['identity_columns']
transactions = pd.read_csv(RAW_DIR / 'train_transaction.csv', usecols=tx_columns)
identities = pd.read_csv(RAW_DIR / 'train_identity.csv', usecols=identity_columns)
test_transactions = pd.read_csv(
    RAW_DIR / 'test_transaction.csv', usecols=['TransactionID', 'TransactionDT']
)
test_identities = pd.read_csv(RAW_DIR / 'test_identity.csv', usecols=['TransactionID'])

tx_contract = source_config['labeled_files']['train_transaction.csv']
id_contract = source_config['labeled_files']['train_identity.csv']
assert len(transactions) == int(tx_contract['rows'])
assert len(identities) == int(id_contract['rows'])
assert transactions['TransactionID'].is_unique
assert identities['TransactionID'].is_unique
assert int(transactions['isFraud'].sum()) == int(source_config['expected_fraud_rows'])
assert int(transactions['TransactionDT'].min()) == int(source_config['transaction_dt_min'])
assert int(transactions['TransactionDT'].max()) == int(source_config['transaction_dt_max'])

test_tx_contract = source_config['unlabeled_files']['test_transaction.csv']
test_id_contract = source_config['unlabeled_files']['test_identity.csv']
assert len(test_transactions) == int(test_tx_contract['rows'])
assert len(test_identities) == int(test_id_contract['rows'])
assert test_transactions['TransactionID'].is_unique
assert test_identities['TransactionID'].is_unique
assert test_identities['TransactionID'].isin(test_transactions['TransactionID']).all()
test_header = pd.read_csv(RAW_DIR / 'test_transaction.csv', nrows=0).columns
assert 'isFraud' not in test_header, 'Official test rows must remain unlabeled.'

native_transactions = transactions.merge(
    identities, on='TransactionID', how='left', validate='one_to_one'
)
assert len(native_transactions) == len(transactions)
display(native_transactions.head())
print('Train rows with identity data:', int(native_transactions['DeviceType'].notna().sum()))
print('Decision-time numeric source features:', len(numeric_source_columns))
print('Decision-time categorical source features:', len(categorical_source_columns))
print('Verified unlabeled test rows:', len(test_transactions))
del test_transactions, test_identities'''
    _cell(notebook, "quality-heading").source = """## Step 4 — Inspect real temporal coverage and class imbalance

The chart uses relative transaction days. It must not be presented as a disclosed
calendar period."""
    _cell(notebook, "quality-plot").source = '''daily_quality = (
    transactions.assign(relative_day=transactions['TransactionDT'] // 86400)
    .groupby('relative_day')['isFraud'].agg(transactions='size', frauds='sum')
)
daily_quality['fraud_rate'] = daily_quality['frauds'] / daily_quality['transactions']
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
daily_quality['transactions'].plot(ax=axes[0], title='Transactions by relative day')
daily_quality['fraud_rate'].plot(ax=axes[1], title='Fraud rate by relative day')
axes[1].set_xlabel('Relative day (source origin undisclosed)')
plt.tight_layout()
display(daily_quality.describe())'''
    _cell(notebook, "convert-heading").source = """## Step 5 — Convert to the canonical schema

The tested adapter hashes masked entity composites and preserves time order. The
hashes are linkage proxies, not de-anonymization."""
    _cell(notebook, "convert-canonical").source = '''from fraud_detection.data.adapters import CANONICAL_COLUMNS, canonicalize_ieee_cis

canonical_transactions = canonicalize_ieee_cis(
    native_transactions,
    timeline_origin=canonical_config['relative_timeline_origin'],
    label_delay_days=int(canonical_config['assumed_label_delay_days']),
    customer_proxy_columns=tuple(canonical_config['customer_proxy_columns']),
    terminal_proxy_columns=tuple(canonical_config['terminal_proxy_columns']),
    numeric_feature_columns=tuple(numeric_source_columns),
    categorical_feature_columns=tuple(categorical_source_columns),
)
assert tuple(canonical_transactions.columns[:len(CANONICAL_COLUMNS)]) == CANONICAL_COLUMNS
assert len(canonical_transactions.filter(regex=r'^ieee_num_').columns) == len(numeric_source_columns)
assert len(canonical_transactions.filter(regex=r'^ieee_cat_').columns) == len(categorical_source_columns)
assert len(canonical_transactions) == len(transactions)
assert int(canonical_transactions['is_fraud'].sum()) == int(source_config['expected_fraud_rows'])
display(canonical_transactions.head())
display(canonical_transactions.dtypes.rename('dtype').to_frame())'''
    _cell(notebook, "save-heading").source = """## Step 6 — Save the private canonical snapshot and provenance manifest

These row-level artifacts remain in the authorized user's Drive and must not be
committed to GitHub or redistributed."""
    _cell(notebook, "save-artifacts").source = '''canonical_transactions.to_parquet(CANONICAL_PATH, index=False, compression='zstd')

manifest = {
    'schema_version': 1,
    'dataset_id': dataset_config['dataset_id'],
    'created_utc': dt.datetime.now(dt.UTC).isoformat(),
    'project_git_commit': GIT_COMMIT,
    'dataset_config': dataset_config,
    'source_files': raw_file_manifest.to_dict(orient='records'),
    'canonical': {
        'path': str(CANONICAL_PATH),
        'sha256': sha256_file(CANONICAL_PATH),
        'rows': len(canonical_transactions),
        'fraud_rows': int(canonical_transactions['is_fraud'].sum()),
        'fraud_rate': float(canonical_transactions['is_fraud'].mean()),
        'customers': int(canonical_transactions['customer_id'].nunique()),
        'terminals': int(canonical_transactions['terminal_id'].nunique()),
        'event_time_min': canonical_transactions['event_time'].min().isoformat(),
        'event_time_max': canonical_transactions['event_time'].max().isoformat(),
        'columns': list(canonical_transactions.columns),
        'decision_time_feature_contract': {
            'numeric_source_columns': numeric_source_columns,
            'categorical_source_columns': categorical_source_columns,
            'identity_features_excluded_from_model': ['id_*', 'DeviceInfo'],
        },
        'dtypes': {name: str(dtype) for name, dtype in canonical_transactions.dtypes.items()},
    },
}
MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('Saved private canonical file:', CANONICAL_PATH)
print('SHA-256:', manifest['canonical']['sha256'])
print('Manifest:', MANIFEST_PATH)'''
    _cell(notebook, "checks-heading").source = """## Final gate

Reload from Drive and verify the artifact against both the source contract and its
manifest. OPTIONAL 02 may run only after this prints `PASS`."""
    _cell(notebook, "readback-check").source = '''from fraud_detection.data.adapters import validate_canonical

saved = validate_canonical(pd.read_parquet(CANONICAL_PATH))
saved_manifest = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
assert len(saved) == int(source_config['labeled_files']['train_transaction.csv']['rows'])
assert int(saved['is_fraud'].sum()) == int(source_config['expected_fraud_rows'])
assert saved_manifest['dataset_id'] == 'ieee-cis-vesta-real-v1'
assert saved_manifest['canonical']['sha256'] == sha256_file(CANONICAL_PATH)
assert saved_manifest['dataset_config']['source']['contains_real_transactions'] is True
assert {row['file'] for row in saved_manifest['source_files']} == set(file_contracts)
assert sum(not row['labeled'] for row in saved_manifest['source_files']) == 2
feature_contract = saved_manifest['canonical']['decision_time_feature_contract']
assert len(feature_contract['numeric_source_columns']) == len(numeric_source_columns)
assert len(feature_contract['categorical_source_columns']) == len(categorical_source_columns)
assert len(saved.filter(regex=r'^ieee_num_').columns) == len(numeric_source_columns)
assert len(saved.filter(regex=r'^ieee_cat_').columns) == len(categorical_source_columns)
print('PASS — verified real-world canonical dataset is ready for OPTIONAL 02')'''
    _cell(notebook, "next-steps").source = """## Next step and evidence boundary

Run OPTIONAL 02 in any fresh Colab session; it loads this private canonical file
from Drive. Do not upload raw, canonical, prediction, or frozen-bundle row-level
files to GitHub.

This dataset improves external realism over a simulator, but a public historical
benchmark cannot prove current production reliability. Before deployment, repeat
the same temporal evaluation, calibration, drift checks, and monitoring on the
authorized production population."""
    nbf.validate(notebook)
    nbf.write(notebook, path)


def harden_downstream(root: Path) -> None:
    path = root / "notebooks/optional/02_traditional_fraud.ipynb"
    notebook = nbf.read(path, as_version=4)
    notebook.cells[0].source = """# OPTIONAL 02 — Compare and freeze enriched traditional fraud models

**Outcome:** consume OPTIONAL 01's verified real-world canonical dataset, compare
six CPU-compatible time-aware model candidates over the expanded IEEE-CIS transaction
feature contract, jointly select the best model/router on chronological validation,
inspect its error/routing profile, and freeze the private Agent hand-off bundle."""
    notebook.cells[1].source = """## Input and expected result

Input is the regenerated private IEEE-CIS canonical Parquet in Drive. This Notebook does not
download data and is independently runnable. It compares logistic regression,
histogram gradient boosting with median imputation or native missing values,
random forest, and LightGBM with and without causal UID history and amount features on the chronological validation
window. Router thresholds are derived from observed validation-score quantiles,
not hard-coded probability values. It produces the selected model, diagnostics, predictions,
split metadata, router policy, metrics, and `ieee-cis-upstream-v1`.

The final test labels remain procedurally sealed here. Notebook 07 opens them once
after the Agent prompt, checkpoints, parser, and policy are frozen, then compares
`upstream_only` with every Agent system on the same full population. This prevents
test results from being used to tune the reviewer.

Historical anonymized benchmark performance is research evidence, not a production
service-level claim. Kaggle's published first-place write-up used stronger boosted-tree
ensembles, engineered client histories, and multiple validation windows. This controlled
CPU experiment compares native IEEE missingness, causal UID history, and amount patterns within
the same 20% review-capacity constraint;
it does not treat Kaggle leaderboard AUC as directly comparable to this time split.
See https://www.kaggle.com/solution-write-up-documentation ."""
    setup = _cell(notebook, "7243e13b").source
    setup = setup.replace("data/canonical/fraud-handbook-v1.parquet", "data/canonical/ieee-cis-vesta-v1.parquet")
    setup = setup.replace("data/canonical/fraud-handbook-v1.manifest.json", "data/canonical/ieee-cis-vesta-v1.manifest.json")
    if "import matplotlib.pyplot as plt" not in setup:
        setup = setup.replace(
            "import pandas as pd",
            "import matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd",
        )
    _cell(notebook, "7243e13b").source = setup
    _cell(notebook, "2a822ba7").source = '''import pyarrow.parquet as pq

dataset_manifest = json.loads(DATASET_MANIFEST.read_text(encoding='utf-8'))
assert dataset_manifest['dataset_id'] == 'ieee-cis-vesta-real-v1'
assert dataset_manifest['dataset_config']['source']['contains_real_transactions'] is True
parquet_file = pq.ParquetFile(RAW)
parquet_columns = parquet_file.schema.names
assert parquet_file.metadata.num_rows == dataset_manifest['canonical']['rows'] == 590_540
assert parquet_columns == dataset_manifest['canonical']['columns']
feature_contract = dataset_manifest['canonical']['decision_time_feature_contract']
numeric_source_features = [name for name in parquet_columns if name.startswith('ieee_num_')]
categorical_source_features = [name for name in parquet_columns if name.startswith('ieee_cat_')]
assert len(numeric_source_features) == len(feature_contract['numeric_source_columns'])
assert len(categorical_source_features) == len(feature_contract['categorical_source_columns'])
tx_audit = pd.read_parquet(
    RAW,
    columns=['transaction_id', 'event_time', 'customer_id', 'is_fraud'],
)
assert int(tx_audit['is_fraud'].sum()) == dataset_manifest['canonical']['fraud_rows'] == 20_663
display(tx_audit.head())
display(pd.Series({
    'rows': len(tx_audit), 'entity_proxies': tx_audit.customer_id.nunique(),
    'fraud_count': int(tx_audit.is_fraud.sum()),
    'fraud_rate': tx_audit.is_fraud.mean(),
    'numeric_source_features': len(numeric_source_features),
    'categorical_source_features': len(categorical_source_features),
    'pseudo_start': tx_audit.event_time.min(),
    'pseudo_end': tx_audit.event_time.max(),
}))'''
    _cell(notebook, "f3a76e68").source = '''tx_audit['event_time'] = pd.to_datetime(
    tx_audit['event_time'], utc=True
)
weekly = tx_audit.groupby(tx_audit.event_time.dt.to_period('W').astype(str)).agg(
    transactions=('transaction_id', 'size'),
    fraud_rate=('is_fraud', 'mean'),
)
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
weekly['transactions'].plot(ax=axes[0], color='#4C78A8')
weekly['fraud_rate'].plot(ax=axes[1], color='#E45756')
axes[0].set_title('Transactions across the source-relative timeline')
axes[0].set_ylabel('Transactions')
axes[1].set_title('Fraud prevalence changes over time')
axes[1].set_ylabel('Fraud rate')
axes[1].set_xlabel('Source-relative week')
for axis in axes:
    axis.grid(axis='y', alpha=0.25)
plt.tight_layout()
display(weekly.describe())

# Release the audit slice before the isolated training subprocess loads the wide table.
import gc
del tx_audit
gc.collect()'''
    _cell(notebook, "8c8cb786").source = """## 3. Compare models and freeze the upstream winner

All six candidates use matured labels, the same chronological calibration and validation
windows, and the same operating constraints. The two LightGBM candidates isolate the
effect of eight source-inspired, point-in-time features; the other models use the
earlier feature contract.
To stay inside a standard Colab CPU runtime, source-native numeric fields are
ranked using matured training rows only and capped at 256; base temporal and all
declared categorical fields remain included. Validation and test never influence
this screening step.
Selection first requires a feasible Router: review rate ≤ 20% overall and in each
half of validation, transaction-level
fraud coverage ≥ 60%, block precision ≥ 80% when auto-blocking is used, and
legitimate blocked value ≤ 1%.
Feasible pairs are ranked by fraud-count coverage, worst-half fraud coverage,
fraud-value coverage, PR-AUC,
then calibration loss. These are project research gates, not production SLAs.

The test rows receive scores for the later frozen benchmark, but this Notebook
does not read or summarize their labels. Expanding-window out-of-fold scores are
generated only for the selected model so later reviewer training never uses
in-sample routing scores."""
    _cell(notebook, "00a89a1d").source = '''import os

previous_metrics = (
    json.loads((BASELINE / 'metrics.json').read_text())
    if (BASELINE / 'metrics.json').is_file() else None
)
previous_manifest = (
    json.loads((BASELINE / 'split_manifest.json').read_text())
    if (BASELINE / 'split_manifest.json').is_file() else None
)
training_environment = os.environ.copy()
training_environment.update({
    'PYTHONUNBUFFERED': '1',
    'OMP_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
    'LOKY_MAX_CPU_COUNT': '2',
})
training_process = subprocess.Popen([
    sys.executable, '-m', 'fraud_detection.cli', 'train-baseline',
    '--config', str(CONFIG), '--data', str(RAW), '--artifacts-dir', str(BASELINE),
], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
   env=training_environment)
assert training_process.stdout is not None
for output_line in training_process.stdout:
    print(output_line, end='')
training_returncode = training_process.wait()
if training_returncode == -9:
    raise MemoryError(
        'The training subprocess was killed by the Colab OOM killer. '
        'The last completed [n/7] stage printed above identifies the pressure point.'
    )
if training_returncode != 0:
    raise RuntimeError(
        f'train-baseline failed with return code {training_returncode}'
    )
metrics = json.loads((BASELINE / 'metrics.json').read_text())
manifest = json.loads((BASELINE / 'split_manifest.json').read_text())
if previous_metrics is not None and previous_manifest is not None and (
    previous_manifest['validation'] == manifest['validation']
):
    print('Previous vs current validation routing:')
    display(pd.DataFrame({
        'previous': {
            'selected_model': previous_metrics['selected_model'],
            'fraud_allowed_rows': previous_metrics['validation_routing']['fraud_allowed_rows'],
            'fraud_count_coverage': previous_metrics['validation_routing']['fraud_count_coverage'],
            'review_rate': previous_metrics['validation_routing']['review_rate'],
            'average_precision': previous_metrics['validation']['average_precision'],
        },
        'current': {
            'selected_model': metrics['selected_model'],
            'fraud_allowed_rows': metrics['validation_routing']['fraud_allowed_rows'],
            'fraud_count_coverage': metrics['validation_routing']['fraud_count_coverage'],
            'review_rate': metrics['validation_routing']['review_rate'],
            'average_precision': metrics['validation']['average_precision'],
        },
    }))
assert 'fraud_count' not in manifest['test'] and 'fraud_prevalence' not in manifest['test']
candidate_table = pd.DataFrame(metrics['candidate_validation']).T
candidate_columns = [
    'average_precision', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy',
    'false_positive', 'false_negative', 'dollar_weighted_recall', 'brier_score',
]
print('Selected model:', metrics['selected_model'])
print('Model discrimination metric:', metrics['selection_metric'])
print('Joint selection: routed fraud count → worst-half coverage → routed fraud value → PR-AUC → calibration')
display(candidate_table[candidate_columns].sort_values(
    metrics['selection_metric'], ascending=False
))
routing_rows = []
for name, values in metrics['candidate_routing'].items():
    routing_rows.append({
        'model': name,
        'feasible': values['feasible'],
        'feature_count': values.get('feature_count'),
        'review_rate': values.get('review_rate'),
        'fraud_value_coverage': values.get('fraud_value_coverage'),
        'fraud_count_coverage': values.get('fraud_count_coverage'),
        'fraud_allowed_rows': values.get('fraud_allowed_rows'),
        'worst_period_fraud_coverage': values.get('worst_period_fraud_coverage'),
        'early_review_rate': values.get('earlier_validation', {}).get('review_rate'),
        'late_review_rate': values.get('later_validation', {}).get('review_rate'),
        'block_precision': values.get('block_precision'),
        'legitimate_value_block_rate': values.get('legitimate_value_block_rate'),
        'reason': values.get('reason'),
    })
candidate_routing_table = pd.DataFrame(routing_rows).set_index('model')
display(candidate_routing_table)
display(pd.DataFrame({name: values for name, values in manifest.items() if isinstance(values, dict)}).T.fillna('SEALED'))
print('Matured training rows:', manifest['matured_training_rows'])'''
    _cell(notebook, "f708f561").source = '''routed = pd.read_parquet(BASELINE / 'review_predictions.parquet')
assert 'is_fraud' not in routed.columns
validation_routed = routed.loc[routed['split'].eq('validation')].copy()
validation_labels = pd.read_parquet(
    RAW,
    columns=['transaction_id', 'is_fraud'],
    filters=[
        ('event_time', '>=', pd.Timestamp(manifest['validation']['start'])),
        ('event_time', '<=', pd.Timestamp(manifest['validation']['end'])),
    ],
)
validation_routed = validation_routed.merge(validation_labels, on='transaction_id', validate='one_to_one')
assert len(validation_routed) == manifest['validation']['rows']
display(pd.crosstab(validation_routed['route_action'], validation_routed['is_fraud'],
                    rownames=['route'], colnames=['is_fraud'], margins=True))
route_summary = validation_routed.groupby('route_action').agg(
    rows=('transaction_id', 'size'),
    fraud_rows=('is_fraud', 'sum'),
    fraud_rate=('is_fraud', 'mean'),
    value=('amount', 'sum'),
).reindex(['allow', 'review', 'block'])
display(route_summary)
display(pd.Series(metrics['validation_routing'], name='validation routing'))
print('Fraud allowed without Agent review:', metrics['validation_routing']['fraud_allowed_rows'])
binary_misses = validation_routed.loc[
    validation_routed['is_fraud'].eq(1)
    & validation_routed['upstream_score'].lt(metrics['operating_threshold'])
]
assert len(binary_misses) == metrics['validation']['false_negative']
print('Binary false negatives by final route:')
display(binary_misses['route_action'].value_counts().reindex(
    ['allow', 'review', 'block'], fill_value=0
).rename('fraud_rows').to_frame())
validation_midpoint = pd.to_datetime(validation_routed['event_time'], utc=True).median()
validation_routed['period'] = np.where(
    pd.to_datetime(validation_routed['event_time'], utc=True) <= validation_midpoint,
    'earlier_validation', 'later_validation',
)
period_rows = []
for period, group in validation_routed.groupby('period', sort=True):
    fraud = group['is_fraud'].eq(1)
    allowed = group['route_action'].eq('allow')
    period_rows.append({
        'period': period, 'rows': len(group), 'fraud_rows': int(fraud.sum()),
        'fraud_allowed_rows': int((fraud & allowed).sum()),
        'fraud_count_coverage': float(1 - (fraud & allowed).sum() / fraud.sum()),
        'review_rate': float(group['route_action'].eq('review').mean()),
    })
period_table = pd.DataFrame(period_rows).set_index('period')
display(period_table)
import yaml
review_cap = float(yaml.safe_load(CONFIG.read_text())['router']['max_review_rate'])
assert period_table['review_rate'].le(review_cap + 1e-12).all(), 'Review cap exceeded in a validation half'
print(
    'Legitimate validation rows sent to Agent review:',
    metrics['validation_routing']['legitimate_review_rows'],
    '(review workload, not final false positives)'
)
print(
    'Legitimate validation rows blocked upstream (false positives):',
    metrics['validation_routing']['legitimate_block_rows']
)'''

    diagnostics_tag = "traditional-validation-diagnostics"
    notebook.cells = [
        cell
        for cell in notebook.cells
        if diagnostics_tag not in cell.metadata.get("tags", [])
    ]
    route_index = next(
        index for index, cell in enumerate(notebook.cells) if cell.get("id") == "f708f561"
    )
    diagnostics_heading = nbf.v4.new_markdown_cell(
        """## 4. Visual validation diagnostics

These figures use validation only. Accuracy is shown because it is familiar, but
it is not the selection metric: with roughly 3.5% fraud, an always-legitimate
classifier can have high accuracy and still be useless. PR-AUC, fraud recall,
false positives, and routed workload are the decision-relevant views."""
    )
    diagnostics_heading["id"] = "traditional-validation-heading"
    diagnostics_heading.metadata["tags"] = [diagnostics_tag]
    diagnostics_code = nbf.v4.new_code_cell(
        '''from sklearn.metrics import precision_recall_curve

comparison_metrics = ['average_precision', 'precision', 'recall', 'f1']
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
candidate_table[comparison_metrics].plot.bar(ax=axes[0], ylim=(0, 1))
axes[0].set_title('Candidate performance on chronological validation')
axes[0].set_xlabel('Model')
axes[0].set_ylabel('Metric value')
axes[0].tick_params(axis='x', rotation=20)
axes[0].grid(axis='y', alpha=0.25)

selected = metrics['validation']
confusion = np.array([
    [selected['true_negative'], selected['false_positive']],
    [selected['false_negative'], selected['true_positive']],
])
image = axes[1].imshow(confusion, cmap='Blues')
for row in range(2):
    for column in range(2):
        axes[1].text(column, row, f'{confusion[row, column]:,}',
                     ha='center', va='center', color='black')
axes[1].set_xticks([0, 1], ['Predicted legitimate', 'Predicted fraud'])
axes[1].set_yticks([0, 1], ['Actually legitimate', 'Actually fraud'])
axes[1].set_title(f"Selected model confusion matrix: {metrics['selected_model']}")
fig.colorbar(image, ax=axes[1], fraction=0.046)
plt.tight_layout()

feasible_routing = candidate_routing_table.loc[
    candidate_routing_table['feasible'],
    ['review_rate', 'fraud_count_coverage', 'fraud_value_coverage', 'block_precision'],
]
if not feasible_routing.empty:
    axis = feasible_routing.plot.bar(figsize=(10, 5), ylim=(0, 1))
    axis.set_title('Feasible model/router pairs on chronological validation')
    axis.set_xlabel('Model')
    axis.set_ylabel('Rate')
    axis.tick_params(axis='x', rotation=20)
    axis.grid(axis='y', alpha=0.25)
    plt.tight_layout()

precision, recall, _ = precision_recall_curve(
    validation_routed['is_fraud'], validation_routed['upstream_score']
)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(recall, precision, color='#4C78A8', linewidth=2)
axes[0].axhline(validation_routed['is_fraud'].mean(), color='gray', linestyle='--',
                label='Fraud prevalence')
axes[0].set(title='Selected model precision-recall curve (validation)',
            xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1))
axes[0].legend()
axes[0].grid(alpha=0.25)

route_counts = pd.crosstab(
    validation_routed['route_action'],
    validation_routed['is_fraud'].map({0: 'Legitimate', 1: 'Fraud'}),
).reindex(['allow', 'review', 'block'], fill_value=0)
route_counts.plot.bar(stacked=True, ax=axes[1], color=['#72B7B2', '#E45756'])
axes[1].set_title('Validation traffic and outcomes by route')
axes[1].set_xlabel('Route action')
axes[1].set_ylabel('Transactions')
axes[1].tick_params(axis='x', rotation=0)
axes[1].grid(axis='y', alpha=0.25)
plt.tight_layout()

router_details = json.loads((BASELINE / 'router_policy.json').read_text())
lower = router_details['policy']['review_score_lower']
upper = router_details['policy']['upstream_block_threshold']
fig, axis = plt.subplots(figsize=(11, 5))
for label, color, name in [(0, '#72B7B2', 'Legitimate'), (1, '#E45756', 'Fraud')]:
    values = validation_routed.loc[
        validation_routed['is_fraud'].eq(label), 'upstream_score'
    ]
    axis.hist(values, bins=60, density=True, alpha=0.50, color=color, label=name)
axis.axvline(lower, color='#F2CF5B', linewidth=2, label='Review lower threshold')
axis.axvline(upper, color='#B279A2', linewidth=2, label='Block threshold')
axis.set_yscale('log')
axis.set_title('Calibrated validation-score distributions and selected Router thresholds')
axis.set_xlabel('Fraud score')
axis.set_ylabel('Density (log scale)')
axis.legend()
axis.grid(axis='y', alpha=0.25)
plt.tight_layout()'''
    )
    diagnostics_code["id"] = "traditional-validation-plots"
    diagnostics_code.metadata["tags"] = [diagnostics_tag]
    notebook.cells[route_index + 1 : route_index + 1] = [
        diagnostics_heading,
        diagnostics_code,
    ]

    bundle_cell = _cell_containing(notebook, "BUNDLE_CONFIG = PROJECT_ROOT")
    bundle_cell.source = '''from fraud_detection.upstream.bundle import load_bundle_config, sha256_file

BUNDLE_CONFIG = PROJECT_ROOT / 'configs/upstream/ieee_cis_v1.yaml'
import shutil

BUNDLE_DIR = DRIVE_ROOT / 'upstream/ieee-cis-upstream-v1'
bundle_config = load_bundle_config(BUNDLE_CONFIG)

if (BUNDLE_DIR / 'upstream_bundle_manifest.json').exists():
    existing_manifest = json.loads(
        (BUNDLE_DIR / 'upstream_bundle_manifest.json').read_text(encoding='utf-8')
    )
    stale_files = []
    for logical_name, relative_path in bundle_config['required_files'].items():
        current_path = DRIVE_ROOT / relative_path
        bundled_record = existing_manifest['files'].get(logical_name)
        if (
            bundled_record is None
            or not current_path.is_file()
            or sha256_file(current_path) != bundled_record['sha256']
        ):
            stale_files.append(logical_name)
    if stale_files:
        print('Replacing stale unpublished bundle:', stale_files)
        shutil.rmtree(BUNDLE_DIR)

if (BUNDLE_DIR / 'upstream_bundle_manifest.json').exists():
    command = [
        sys.executable, '-m', 'fraud_detection.cli', 'verify-upstream-bundle',
        '--bundle-dir', str(BUNDLE_DIR),
    ]
else:
    command = [
        sys.executable, '-m', 'fraud_detection.cli', 'freeze-upstream-bundle',
        '--config', str(BUNDLE_CONFIG), '--workspace-root', str(DRIVE_ROOT),
        '--output-dir', str(BUNDLE_DIR),
    ]

result = subprocess.run(command, check=True, capture_output=True, text=True)
bundle_result = json.loads(result.stdout)
assert bundle_result['verified'] is True
display(pd.DataFrame([bundle_result]))
print('Agent-track input:', BUNDLE_DIR)'''
    bundle_heading = _cell_containing(notebook, "Freeze the hand-off bundle")
    bundle_heading.source = bundle_heading.source.replace("## 4.", "## 5.")
    bundle_heading.source = bundle_heading.source.replace(
        "contract and records a SHA-256 digest for every file. Re-running the Agent track\n"
        "does not retrain this model.",
        "contract and records a SHA-256 digest for every file. If this unpublished bundle\n"
        "contains older training outputs, the cell replaces that bundle with the current\n"
        "outputs. Re-running the Agent track does not retrain this model.",
    )
    notebook.cells[-1].source = """## Evidence boundary

- The upstream model and review router are frozen before Agent/Qwen comparisons.
- Candidate selection and every diagnostic above use validation, not final test.
- Notebook 07 opens final test once and reports the exact `upstream_only` versus
  Agent accuracy, precision, recall, false positives, false negatives, and value recall.
- The split is chronological on the source-relative timeline.
- Entity IDs are hashed masked-field proxies, not known people or merchants.
- The expanded IEEE transaction fields improve this offline benchmark, but the
  saved model is not deployable until the same fields are proven available at
  authorization time and the online feature pipeline reproduces them exactly.
- Production use still requires authorized in-domain data, recalibration, drift
  monitoring, and a policy/cost review."""
    nbf.validate(notebook)
    nbf.write(notebook, path)

    path = root / "notebooks/01_load_upstream_bundle.ipynb"
    notebook = nbf.read(path, as_version=4)
    notebook.cells[0].source = """# 01 — Load and verify the frozen IEEE-CIS/Vesta upstream stack

**Outcome:** verify and install the immutable real-world-data traditional-model
bundle before beginning Agent, prompt, or Qwen comparisons. This Notebook does not
download Kaggle data or train a model."""
    notebook.cells[1].source = """## Input and expected result

The bundle is created privately by OPTIONAL 01 and OPTIONAL 02 from Vesta's
anonymized real-world e-commerce transactions. Kaggle competition restrictions
apply; do not publish the bundle or its row-level artifacts.

The final gate verifies hashes, schemas, allowed routes, and fixed splits. Passing
it establishes reproducibility, not present-day production validity. The model is not
loaded into this notebook's Python memory: downstream notebooks read the verified
Drive artifacts in their own Colab sessions. Notebook 02 can run independently.
Its prompt experiment uses frozen scores and routes; the seven-file hand-off
does not include `model.joblib` for scoring new transactions."""
    setup_cell = _cell_containing(notebook, "CONFIG = PROJECT_ROOT / 'configs/upstream/")
    setup = setup_cell.source.replace(
        "configs/upstream/fraud_handbook_v1.yaml", "configs/upstream/ieee_cis_v1.yaml"
    ).replace(
        "upstream/fraud-handbook-upstream-v1", "upstream/ieee-cis-upstream-v1"
    ).replace(
        "f'{PROJECT_ROOT}[dev]'", "str(PROJECT_ROOT)"
    )
    setup_cell.source = setup
    verify_install_cell = _cell_containing(
        notebook, "'install-upstream-bundle'"
    )
    verify_install_cell.source = '''install = subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'install-upstream-bundle',
    '--bundle-dir', str(BUNDLE_DIR), '--workspace-root', str(DRIVE_ROOT),
], check=True, capture_output=True, text=True)
installation = json.loads(install.stdout)
assert installation['verified'] is True
verification = installation
display(pd.DataFrame([installation]))'''
    inspect_cell = _cell_containing(notebook, "CANONICAL = DRIVE_ROOT / bundle_config")
    inspect_cell.source = '''CANONICAL = DRIVE_ROOT / bundle_config['required_files']['canonical_dataset']
PREDICTIONS = DRIVE_ROOT / bundle_config['required_files']['review_predictions']

# Bound memory: this gate needs only one canonical column and three prediction columns.
canonical_time = pd.read_parquet(CANONICAL, columns=['event_time'])
predictions = pd.read_parquet(
    PREDICTIONS,
    columns=['transaction_id', 'route_action', 'split'],
)
assert predictions['transaction_id'].astype(str).is_unique
assert set(predictions['route_action']) <= {'allow', 'review', 'block'}
assert {'train_oof', 'validation', 'test'} <= set(predictions['split'])

safe = predictions.loc[predictions['split'].isin(['train_oof', 'validation'])]
display(pd.crosstab(safe['split'], safe['route_action'], margins=True))
display(pd.DataFrame([{
    'canonical_rows': len(canonical_time),
    'prediction_rows': len(predictions),
    'start': canonical_time['event_time'].min(),
    'end': canonical_time['event_time'].max(),
    'bundle_manifest_sha256': verification['manifest_sha256'],
}]))'''
    nbf.validate(notebook)
    nbf.write(notebook, path)


def harden_final_evaluation(root: Path) -> None:
    path = root / "notebooks/07_frozen_evaluation.ipynb"
    notebook = nbf.read(path, as_version=4)
    _cell_containing(notebook, "## 4. Inspect").source = """## 4. Inspect and visualize end-to-end outcomes

The primary table is `population`. It compares `upstream_only` and each composed
Agent system on exactly the same full test population. `reviewer` metrics are
conditional diagnostics and must not be presented as end-to-end performance.
Accuracy is included for completeness, but fraud is imbalanced, so promotion is
governed by recall/value recall, false positives, and the declared guardrails."""

    plot_tag = "end-to-end-evaluation-plots"
    notebook.cells = [
        cell for cell in notebook.cells if plot_tag not in cell.metadata.get("tags", [])
    ]
    table_index = next(
        index
        for index, cell in enumerate(notebook.cells)
        if "population_rows = {'upstream_only'" in cell.source
    )
    plot_heading = nbf.v4.new_markdown_cell(
        """### Full-population lift and error counts

The first chart compares quality metrics on a common 0–1 scale. The second shows
the absolute false-positive and false-negative workload. A reviewer only adds
value when the end-to-end system improves without violating harm/capacity gates."""
    )
    plot_heading["id"] = "end-to-end-evaluation-heading"
    plot_heading.metadata["tags"] = [plot_tag]
    plot_code = nbf.v4.new_code_cell(
        '''import matplotlib.pyplot as plt

population_table = pd.DataFrame(population_rows).T
quality_metrics = ['accuracy', 'precision', 'recall', 'f1', 'dollar_weighted_recall']
error_metrics = ['false_positive', 'false_negative']

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
population_table[quality_metrics].plot.bar(ax=axes[0], ylim=(0, 1))
axes[0].set_title('End-to-end quality on the frozen test population')
axes[0].set_xlabel('System')
axes[0].set_ylabel('Metric value')
axes[0].tick_params(axis='x', rotation=20)
axes[0].grid(axis='y', alpha=0.25)

population_table[error_metrics].plot.bar(ax=axes[1], color=['#E45756', '#F2CF5B'])
axes[1].set_title('Customer-impacting errors on the frozen test population')
axes[1].set_xlabel('System')
axes[1].set_ylabel('Transactions')
axes[1].tick_params(axis='x', rotation=20)
axes[1].grid(axis='y', alpha=0.25)
plt.tight_layout()

upstream = population_table.loc['upstream_only']
lift_columns = [
    'accuracy', 'precision', 'recall', 'f1', 'dollar_weighted_recall',
    'false_positive', 'false_negative', 'legitimate_value_decline_rate',
]
lift_vs_upstream = population_table[lift_columns].subtract(upstream[lift_columns])
display(lift_vs_upstream.drop(index='upstream_only'))'''
    )
    plot_code["id"] = "end-to-end-evaluation-plots"
    plot_code.metadata["tags"] = [plot_tag]
    notebook.cells[table_index + 1 : table_index + 1] = [plot_heading, plot_code]
    nbf.validate(notebook)
    nbf.write(notebook, path)


def harden_dataset_notebooks(root: Path) -> None:
    harden_optional_ingestion(root / "notebooks/optional/01_prepare_main_dataset.ipynb")
    harden_downstream(root)
    harden_final_evaluation(root)
    replacements = {
        "data/canonical/fraud-handbook-v1.parquet": "data/canonical/ieee-cis-vesta-v1.parquet",
        "data/canonical/fraud-handbook-v1.manifest.json": "data/canonical/ieee-cis-vesta-v1.manifest.json",
        "configs/upstream/fraud_handbook_v1.yaml": "configs/upstream/ieee_cis_v1.yaml",
        "upstream/fraud-handbook-upstream-v1": "upstream/ieee-cis-upstream-v1",
    }
    for path in sorted((root / "notebooks").rglob("*.ipynb")):
        notebook = nbf.read(path, as_version=4)
        changed = False
        for cell in notebook.cells:
            if "legacy-handbook-cleanup" in cell.metadata.get("tags", []):
                continue
            revised = cell.source
            for old, new in replacements.items():
                revised = revised.replace(old, new)
            if revised != cell.source:
                cell.source = revised
                changed = True
        if changed:
            nbf.validate(notebook)
            nbf.write(notebook, path)


if __name__ == "__main__":
    harden_dataset_notebooks(Path(__file__).resolve().parents[1])
