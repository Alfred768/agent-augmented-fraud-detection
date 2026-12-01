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
count and file size is checked; SHA-256 is computed for all four files and checked
against the pinned digest where the project has one."""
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
    _cell(notebook, "native-load-heading").source = """## Step 3 — Load only the required columns and validate the native tables

The train transaction table owns the label and amount; identity tables are joined
by `TransactionID`. Test is checked as a complete unlabeled inference snapshot.
Exact source counts and timeline bounds are gates, not informational prints."""
    _cell(notebook, "load-native").source = '''tx_columns = canonical_config['transaction_columns']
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
)
assert tuple(canonical_transactions.columns) == CANONICAL_COLUMNS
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
    notebook.cells[0].source = """# OPTIONAL 02 — Train the traditional model on IEEE-CIS/Vesta

**Outcome:** consume OPTIONAL 01's verified real-world canonical dataset, train a
time-aware traditional fraud model and router, then freeze the private upstream
bundle required by the Agent and Qwen track."""
    notebook.cells[1].source = """## Input and expected result

Input is the private IEEE-CIS canonical Parquet in Drive. This Notebook does not
download data and is independently runnable. It produces predictions, temporal
split metadata, router policy, metrics, and `ieee-cis-upstream-v1`.

Historical anonymized benchmark performance is research evidence, not a production
service-level claim."""
    setup = _cell(notebook, "7243e13b").source
    setup = setup.replace("data/canonical/fraud-handbook-v1.parquet", "data/canonical/ieee-cis-vesta-v1.parquet")
    setup = setup.replace("data/canonical/fraud-handbook-v1.manifest.json", "data/canonical/ieee-cis-vesta-v1.manifest.json")
    _cell(notebook, "7243e13b").source = setup
    _cell(notebook, "2a822ba7").source = '''dataset_manifest = json.loads(DATASET_MANIFEST.read_text(encoding='utf-8'))
assert dataset_manifest['dataset_id'] == 'ieee-cis-vesta-real-v1'
assert dataset_manifest['dataset_config']['source']['contains_real_transactions'] is True
tx = pd.read_parquet(RAW)
assert len(tx) == dataset_manifest['canonical']['rows'] == 590_540
assert int(tx['is_fraud'].sum()) == dataset_manifest['canonical']['fraud_rows'] == 20_663
assert list(tx.columns) == dataset_manifest['canonical']['columns']
display(tx.head())
display(pd.Series({
    'rows': len(tx), 'entity_proxies': tx.customer_id.nunique(),
    'fraud_count': int(tx.is_fraud.sum()), 'fraud_rate': tx.is_fraud.mean(),
    'pseudo_start': tx.event_time.min(), 'pseudo_end': tx.event_time.max(),
}))'''
    bundle_cell = _cell_containing(notebook, "BUNDLE_CONFIG = PROJECT_ROOT")
    bundle_cell.source = bundle_cell.source.replace(
        "configs/upstream/fraud_handbook_v1.yaml", "configs/upstream/ieee_cis_v1.yaml"
    ).replace("upstream/fraud-handbook-upstream-v1", "upstream/ieee-cis-upstream-v1")
    notebook.cells[-1].source = """## Evidence boundary

- The upstream model and review router are frozen before Agent/Qwen comparisons.
- The split is chronological on the source-relative timeline.
- Entity IDs are hashed masked-field proxies, not known people or merchants.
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
it establishes reproducibility, not present-day production validity."""
    setup_cell = _cell_containing(notebook, "CONFIG = PROJECT_ROOT / 'configs/upstream/")
    setup = setup_cell.source.replace(
        "configs/upstream/fraud_handbook_v1.yaml", "configs/upstream/ieee_cis_v1.yaml"
    ).replace("upstream/fraud-handbook-upstream-v1", "upstream/ieee-cis-upstream-v1")
    setup_cell.source = setup
    inspect_cell = _cell_containing(notebook, "CANONICAL = DRIVE_ROOT / bundle_config")
    inspect = inspect_cell.source
    inspect = inspect.replace(
        "required_source_metadata = {'kind', 'contains_real_transactions', 'intended_use', 'prohibited_claim'}",
        "required_source_metadata = {'kind', 'contains_real_transactions', 'provider', 'redistribution_policy'}",
    ).replace(
        "source['kind'] == 'synthetic_simulator_output'",
        "source['kind'] == 'anonymized_real_world_ecommerce_transactions'",
    ).replace(
        "source['contains_real_transactions'] is False",
        "source['contains_real_transactions'] is True",
    ).replace("explicit synthetic-data contract", "explicit real-world-data contract")
    inspect_cell.source = inspect
    nbf.validate(notebook)
    nbf.write(notebook, path)


def harden_dataset_notebooks(root: Path) -> None:
    harden_optional_ingestion(root / "notebooks/optional/01_prepare_main_dataset.ipynb")
    harden_downstream(root)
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
