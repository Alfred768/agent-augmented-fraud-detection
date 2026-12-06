from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from colab_bootstrap import normalize_notebook

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/04_freeze_benchmark.ipynb"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    markdown(
        """
# 04 — Freeze the contextual-fraud benchmark

**Outcome:** turn the data, router, selected prompt, metrics, and test-access rule into one versioned benchmark before any checkpoint is promoted or the final test is opened.

This notebook does not train a model and does not score test. It creates the contract that notebooks 05–07 must obey.
"""
    ),
    markdown(
        """
## References, inputs, and expected artifacts

**Read first**

- [Project benchmark protocol](../docs/benchmark-protocol.md)
- [Machine-readable benchmark specification](../configs/benchmarks/contextual_fraud_v1.yaml)
- [Fraud Detection Handbook validation strategies](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_5_ModelValidationAndSelection/ValidationStrategies.html)
- [Coinbase Part 2: task-specific evaluation](https://www.coinbase.com/blog/part-two-owning-intelligence-series)

**Inputs from earlier notebooks**

- notebook 01's verified upstream bundle (canonical data, predictions, split, router, and artifact manifests); and
- notebook 03's validation selection report and selected-prompt manifest.

The three worker notebooks only produce inference outputs. After all four variants have
finished, return to notebook 03: step 6 writes the validation report and step 8 writes
the selected-prompt manifest. A worker checkpoint does not finish either step.

**Expected artifacts**

```text
artifacts/benchmark/contextual-fraud-review-v1/
  benchmark_manifest.json
  population.parquet
  labels_validation.parquet
  labels_test.parquet
  metric_contract.json
  verification_report.json
```

`labels_test.parquet` is a procedurally sealed evaluator artifact. Do not display or read it in this notebook.
"""
    ),
    markdown(
        """
## 0. Setup and paths

Run this in the same repository revision used for notebooks 01–03. Persistent inputs and outputs remain on Google Drive.
"""
    ),
    code(
        """
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml
from google.colab import drive

drive.mount('/content/drive')

REPO_ROOT = Path('/content/agent-augmented-fraud-detection')
DRIVE_ROOT = Path('/content/drive/MyDrive/fraud-detection-reproduction')

subprocess.run([sys.executable, '-m', 'pip', 'install', str(REPO_ROOT)], check=True)

SPEC = REPO_ROOT / 'configs/benchmarks/contextual_fraud_v1.yaml'
CANONICAL_DATA = DRIVE_ROOT / 'data/canonical/ieee-cis-vesta-v1.parquet'
UPSTREAM_DIR = DRIVE_ROOT / 'artifacts/traditional/public'
PROMPT_REPORT = DRIVE_ROOT / 'reports/prompt-engineering-v3-validation.json'
SELECTED_PROMPT = DRIVE_ROOT / 'data/processed/selected_prompt_manifest.json'
BENCHMARK_DIR = DRIVE_ROOT / 'artifacts/benchmark/contextual-fraud-review-v1'

required = [
    SPEC,
    CANONICAL_DATA,
    UPSTREAM_DIR / 'review_predictions.parquet',
    UPSTREAM_DIR / 'split_manifest.json',
    UPSTREAM_DIR / 'router_policy.json',
    UPSTREAM_DIR / 'artifact_manifest.json',
    PROMPT_REPORT,
    SELECTED_PROMPT,
]
missing = [str(path) for path in required if not path.exists()]
if missing:
    details = []
    if not PROMPT_REPORT.exists() or not SELECTED_PROMPT.exists():
        variant_names = yaml.safe_load(
            (REPO_ROOT / 'configs/prompt/experiment_variants.yaml').read_text()
        )['variants']
        output_dir = DRIVE_ROOT / 'artifacts/prompt-engineering'
        unfinished = [
            name for name in variant_names
            if not (output_dir / f'{name}-validation.parquet').exists()
        ]
        if unfinished:
            details.append('Worker outputs still unfinished: ' + ', '.join(unfinished))
            details.append('A .partial.jsonl checkpoint does not count as a finished output.')
        elif not PROMPT_REPORT.exists():
            details.append(
                'All four inference outputs exist. Reopen notebook 03 and complete its '
                'comparison step 6, then its prompt-freeze step 8.'
            )
        else:
            decision = json.loads(PROMPT_REPORT.read_text()).get('decision', {})
            if decision.get('selected_prompt'):
                details.append('Notebook 03 has a selection report; complete its step 8.')
            else:
                details.append(
                    'Notebook 03 selected no prompt. Inspect the report decision and '
                    'gate_failures before freezing a benchmark.'
                )
    raise FileNotFoundError('Freeze inputs missing:\\n' + '\\n'.join(missing + details))
print('All freeze inputs exist.')
"""
    ),
    markdown(
        """
## 1. Inspect the protocol before freezing

The benchmark has one business question, one primary metric, named guardrails, and a separate uncertainty rule. Changing any value after looking at test creates a new benchmark version.
"""
    ),
    code(
        """
spec = yaml.safe_load(SPEC.read_text())

metric_rows = []
for role in ['primary', 'secondary']:
    for metric in spec['metrics'][role]:
        metric_rows.append({
            'role': role,
            'metric': metric['id'],
            'direction': metric['direction'],
            'definition': metric.get('definition', ''),
            'minimum_lift': metric.get('minimum_absolute_lift_over_upstream'),
        })

display(pd.DataFrame(metric_rows))
display(pd.DataFrame([
    {'guardrail': key, 'value': value}
    for key, value in spec['guardrails'].items()
]))
print('Primary question:', spec['objective']['question'])
print('Uncertainty:', spec['uncertainty'])
"""
    ),
    markdown(
        """
## 2. Verify that prompt selection used validation only

The benchmark will reject `main`, `latest`, or a blank model revision. It also rejects a selected-prompt manifest that does not explicitly say `selection_splits: [validation]`.
"""
    ),
    code(
        """
prompt_report = json.loads(PROMPT_REPORT.read_text())
selected_prompt = json.loads(SELECTED_PROMPT.read_text())

assert selected_prompt['selection_splits'] == ['validation']
assert prompt_report['decision']['selected_prompt'] == selected_prompt['selected_prompt']
assert prompt_report['model'] == selected_prompt['model']
assert selected_prompt['model']['revision'] not in {None, '', 'main', 'latest'}

display(pd.DataFrame([{
    'selected_prompt': selected_prompt['selected_prompt'],
    'prompt_version': selected_prompt['prompt_version'],
    'model_id': selected_prompt['model']['id'],
    'model_revision': selected_prompt['model']['revision'],
    'selection_split': selected_prompt['selection_splits'][0],
    'next_step': selected_prompt['post_training_recommendation'],
}]))
"""
    ),
    markdown(
        """
## 3. Freeze the benchmark

This command validates the canonical row and fraud counts, verifies prediction IDs/times/labels against the canonical dataset, checks the selected prompt and immutable model revision, materializes label-separated cohorts, and hashes every source and generated artifact.

It intentionally exposes validation outcome counts in the manifest but not test outcome counts.
"""
    ),
    code(
        """
subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'freeze-benchmark',
    '--spec', str(SPEC),
    '--data', str(CANONICAL_DATA),
    '--predictions', str(UPSTREAM_DIR / 'review_predictions.parquet'),
    '--split-manifest', str(UPSTREAM_DIR / 'split_manifest.json'),
    '--router-policy', str(UPSTREAM_DIR / 'router_policy.json'),
    '--upstream-artifact-manifest', str(UPSTREAM_DIR / 'artifact_manifest.json'),
    '--prompt-selection-report', str(PROMPT_REPORT),
    '--selected-prompt-manifest', str(SELECTED_PROMPT),
    '--output-dir', str(BENCHMARK_DIR),
], check=True)
"""
    ),
    markdown(
        """
## 4. Inspect the safe manifest view

The following view is safe before final testing: it displays cohort identity, time range, and review volume, but no test fraud count or prevalence.
"""
    ),
    code(
        """
manifest = json.loads((BENCHMARK_DIR / 'benchmark_manifest.json').read_text())

assert manifest['test_status'] == 'procedurally_sealed'
assert manifest['cohorts']['test']['labels_exposed_in_manifest'] is False
assert 'fraud_rows' not in manifest['cohorts']['test']
assert 'fraud_prevalence' not in manifest['cohorts']['test']

safe_rows = []
for split, values in manifest['cohorts'].items():
    safe_rows.append({
        'split': split,
        'rows': values['rows'],
        'start': values['start'],
        'end': values['end'],
        'review_rows': values['review_rows'],
        'review_rate': values['review_rate'],
        'population_sha256': values['population_cohort_sha256'],
        'fraud_rows': values.get('fraud_rows', 'SEALED'),
        'fraud_prevalence': values.get('fraud_prevalence', 'SEALED'),
    })
display(pd.DataFrame(safe_rows))

print('Benchmark ID:', manifest['benchmark_id'])
print('Prompt:', manifest['prompt']['selected_prompt'], manifest['prompt']['prompt_version'])
print('Test status:', manifest['test_status'])
"""
    ),
    markdown(
        """
## 5. Verify artifact integrity

Run this check before every validation or test score. If a cohort, label file, or metric contract changes by even one byte, verification fails.
"""
    ),
    code(
        """
result = subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'verify-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR),
], check=True, capture_output=True, text=True)

verification = json.loads(result.stdout)
assert verification['verified'] is True
display(pd.DataFrame([verification]))
"""
    ),
    markdown(
        """
## 6. Understand what later notebooks are allowed to do

- **Notebook 05:** score the frozen base model and optional SFT/DPO candidates on validation.
- **Notebook 06:** if justified, train on `train_oof` and select a GRPO checkpoint on validation.
- **Notebook 07:** verify the manifest, freeze the experiment card, generate test outputs, then call `score-benchmark --split test --unseal-test` once.

Validation scoring has this form:

```bash
python -m fraud_detection.cli score-benchmark \
  --benchmark-dir "$BENCHMARK_DIR" \
  --split validation \
  --system qwen_base_selected_prompt=/path/to/validation.parquet \
  --output /path/to/frozen_validation_scorecard.json
```

Do not add `--unseal-test` during development. General LLM benchmarks such as instruction-following tests remain a separate regression table and cannot substitute for this fraud benchmark.
"""
    ),
    markdown(
        """
## Acceptance gate

Continue only when:

1. every input exists and has a recorded hash;
2. prompt selection is validation-only and the base revision is immutable;
3. the validation and test transaction IDs are disjoint;
4. the model-visible population artifact contains no `is_fraud` column;
5. `verify-benchmark` returns `verified: true`; and
6. the test manifest view shows `SEALED` rather than test outcome counts.

Expected result: a benchmark directory whose manifest hash can be copied into every later scorecard. No model-quality conclusion is produced by this notebook.
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
        "colab": {"name": "04_freeze_benchmark.ipynb", "provenance": []},
    },
)
nbf.write(notebook, OUTPUT)
normalize_notebook(OUTPUT)
print(OUTPUT)
