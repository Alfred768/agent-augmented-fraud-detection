"""Build the Agent-track prompt notebook and keep later notebooks prompt-aware."""

from __future__ import annotations

from pathlib import Path
from textwrap import indent

import nbformat as nbf
from colab_bootstrap import normalize_all

ROOT = Path(__file__).resolve().parents[1]


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


def build_prompt_notebook() -> None:
    cells = [
        markdown(
            """
# 03 — Prompt engineering before post-training

**Outcome:** prove that the production reviewer receives all five evidence components, measure how prompt changes alter a *frozen* Qwen3.5-4B reviewer, select a prompt on validation data, and decide whether model-weight post-training is justified.

This notebook does not assume that post-training must win. A prompt-only solution is the preferred result when it clears the predeclared quality and operational gates.
"""
        ),
        markdown(
            """
## References, inputs, and expected artifacts

**Primary references:** [Coinbase Part 1](https://www.coinbase.com/blog/part-one-how-coinbase-built-evaluated-and-post-trained-a-fraud-agent), [Part 2](https://www.coinbase.com/blog/part-two-owning-intelligence-series), and the project [evaluation protocol](../docs/evaluation-protocol.md).

**Implementation references:** [online prompt builder](../src/fraud_detection/serving/prompt.py), [offline renderer](../src/fraud_detection/prompts/render.py), [variant registry loader](../src/fraud_detection/prompts/variants.py), and [prompt comparison gates](../src/fraud_detection/evaluation/prompt_experiments.py).

**Inputs:** the verified frozen upstream bundle installed by notebook 01. Prompt selection uses `validation` only; the formal `test` split stays closed.

**Expected artifacts:**

- `data/processed/prompt-variants/*.jsonl`: identical validation cohort rendered with each prompt.
- `artifacts/prompt-engineering/*-validation.parquet`: frozen-model responses.
- `reports/prompt-engineering-v3-validation.json`: v3 repair metrics, gates, and selected prompt.
- `data/processed/prompt-variants/calibration_examples_v3*.json`: deterministic matured `train_oof` calibration examples and provenance.
- `data/processed/review_prompts.jsonl`: the selected prompt re-rendered for `train_oof` and `validation`, used by notebooks 05 and 06.

There is no expected winning variant. The valid result may be “repair the prompt,” “freeze the prompt and skip quality-driven post-training,” or “freeze the best prompt and run post-training.”
"""
        ),
        markdown(
            """
## 0. Setup and experiment controls

Use one immutable model revision for every variant. A row limit is for plumbing checks only and must be zero for selection. Colab timing is recorded for within-session comparison, but it is not a production latency claim.
"""
        ),
        code(
            """
%pip install -q -U 'transformers>=5.18' accelerate pyyaml pyarrow matplotlib
"""
        ),
        code(
            """
from google.colab import drive

drive.mount('/content/drive')

import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

PROJECT_ROOT = Path('/content/agent-augmented-fraud-detection')
DRIVE_ROOT = Path('/content/drive/MyDrive/fraud-detection-reproduction')
subprocess.run([sys.executable, '-m', 'pip', 'install', str(PROJECT_ROOT)], check=True)

from fraud_detection.evaluation.llm import attach_llm_decisions
from fraud_detection.evaluation.prompt_experiments import (
    PromptPromotionGates,
    evaluate_prompt_variants,
    risk_level_transition,
    select_prompt_or_recommend_post_training,
)

CONFIG = PROJECT_ROOT / 'configs/base.yaml'
SOURCE_VARIANT_REGISTRY = PROJECT_ROOT / 'configs/prompt/experiment_variants.yaml'
V3_VARIANT_SPEC = PROJECT_ROOT / 'configs/prompt/experiment_variant_v3.yaml'
GATE_CONFIG = PROJECT_ROOT / 'configs/prompt/promotion_gates.yaml'
CANONICAL_DATA = DRIVE_ROOT / 'data/canonical/ieee-cis-vesta-v1.parquet'
BASELINE = DRIVE_ROOT / 'artifacts/traditional/public'
PREDICTIONS = BASELINE / 'review_predictions.parquet'
PROMPT_DIR = DRIVE_ROOT / 'data/processed/prompt-variants'
VARIANT_REGISTRY = PROMPT_DIR / 'experiment_variants_v3.yaml'
V3_CALIBRATION = PROMPT_DIR / 'calibration_examples_v3.json'
V3_CALIBRATION_MANIFEST = PROMPT_DIR / 'calibration_examples_v3.manifest.json'
OUTPUT_DIR = DRIVE_ROOT / 'artifacts/prompt-engineering'
REPORT_PATH = DRIVE_ROOT / 'reports/prompt-engineering-v3-validation.json'
CANONICAL_PROMPTS = DRIVE_ROOT / 'data/processed/review_prompts.jsonl'

MODEL_ID = 'Qwen/Qwen3.5-4B'
MODEL_REVISION = None  # Resolved to a fixed Hugging Face commit before inference.
RUN_PROMPT_INFERENCE = True
INFERENCE_VARIANTS = ['current_only_v0']  # Other variants run in separate worker notebooks.
EVAL_LIMIT = 0  # Must remain zero for prompt selection.
MAX_PROMPT_LENGTH = 16384  # Evaluation guardrail; no truncation.
BLOCK_AT_OR_ABOVE = 5  # Predeclared for the v3 repair experiment.

for path in [PROMPT_DIR, OUTPUT_DIR, REPORT_PATH.parent, CANONICAL_PROMPTS.parent]:
    path.mkdir(parents=True, exist_ok=True)
assert CANONICAL_DATA.exists(), 'Run mainline notebook 01 and install the upstream bundle first.'
assert PREDICTIONS.exists(), 'The installed upstream bundle is missing review predictions.'
"""
        ),
        markdown(
            """
## 1. Make the five model-visible inputs explicit

For every reviewed transaction, the same builder used in serving assembles:

1. **Current transaction** — always present.
2. **Strictly prior recent transactions** — bounded, most-recent-first retention under the token budget.
3. **Engineered historical summary** — rolling velocity, amount, and continuity features computed once from the same evidence snapshot.
4. **Fraud-review guidance** — versioned natural-language review policy.
5. **Calibration examples** — versioned input/output demonstrations.

The online path is `evidence store → prepare_online_evidence → FraudPromptBuilder.build_prepared → Qwen reviewer → strict parser → deterministic policy`. Labels never enter model-visible messages.
"""
        ),
        code(
            """
registry_document = yaml.safe_load(SOURCE_VARIANT_REGISTRY.read_text())
v3_document = yaml.safe_load(V3_VARIANT_SPEC.read_text())
v3_name = v3_document['name']
v3_values = v3_document['variant']
v3_values['calibration_path'] = str(V3_CALIBRATION)
registry_document['variants'][v3_name] = v3_values
VARIANT_REGISTRY.write_text(
    yaml.safe_dump(registry_document, sort_keys=False), encoding='utf-8'
)
registry = registry_document['variants']
component_table = pd.DataFrame({
    name: {
        'current_transaction': True,
        'recent_history': values['components']['include_history'],
        'historical_summary': values['components']['include_historical_summary'],
        'fraud_guidance': values['components']['include_guidance'],
        'calibration_examples': values['components']['include_calibration_examples'],
        'upstream_router_context': values['components'].get('include_upstream_context', False),
        'version': values['version'],
    }
    for name, values in registry.items()
}).T
display(component_table)
"""
        ),
        markdown(
            """
## 2. Render controlled prompt variants on one validation cohort

The ablation sequence answers increasingly specific questions:

- `current_only_v0`: what can the frozen model infer from the transaction alone?
- `history_guidance_v1`: do raw sequence context and reviewer guidance help?
- `full_context_v1`: does adding engineered summaries and examples help?
- `full_context_v2`: does clearer sequence reasoning, counterevidence, and calibration improve behavior without changing weights?
- `full_context_v3`: do matured `train_oof` examples plus the frozen upstream score repair the near-random risk ranking while reserving level 5 for automatic decline?

Every variant must contain the same transaction IDs in the same order.
"""
        ),
        code(
            """
subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'build-prompt-calibration',
    '--config', str(CONFIG),
    '--data', str(CANONICAL_DATA),
    '--predictions', str(PREDICTIONS),
    '--guidance', str(PROJECT_ROOT / registry['full_context_v3']['guidance_path']),
    '--seed-calibration', str(PROJECT_ROOT / 'configs/prompt/calibration_examples_v2.json'),
    '--output', str(V3_CALIBRATION),
    '--manifest', str(V3_CALIBRATION_MANIFEST),
    '--prompt-version', registry['full_context_v3']['version'],
    '--target-input-tokens', str(registry['full_context_v3']['target_input_tokens']),
], check=True)
v3_calibration_manifest = json.loads(V3_CALIBRATION_MANIFEST.read_text())
display(pd.DataFrame(v3_calibration_manifest['selection'])[[
    'risk_level', 'rationale', 'upstream_score', 'score_quantile_target',
]])

subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'build-prompt-variants',
    '--config', str(CONFIG),
    '--variants', str(VARIANT_REGISTRY),
    '--data', str(CANONICAL_DATA),
    '--predictions', str(PREDICTIONS),
    '--output-dir', str(PROMPT_DIR),
    '--splits', 'validation',
], check=True)

manifest = json.loads((PROMPT_DIR / 'manifest.json').read_text())
display(pd.DataFrame(manifest['variants']).T[
    ['version', 'rows', 'cohort_sha256', 'guidance_sha256', 'calibration_sha256']
])
"""
        ),
        markdown(
            """
## 3. Inspect the fully integrated reviewer request

This inspection is deliberately concrete: it displays the actual rendered messages and verifies that ground truth remains trainer/evaluator metadata rather than prompt content.
"""
        ),
        code(
            """
def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

full_rows = read_jsonl(PROMPT_DIR / 'full_context_v2.jsonl')
v3_rows = read_jsonl(PROMPT_DIR / 'full_context_v3.jsonl')
assert full_rows, 'The frozen upstream bundle contains an empty validation review cohort.'
assert v3_rows, 'The v3 prompt repair contains an empty validation review cohort.'
sample = v3_rows[0]
final_payload = json.loads(sample['messages'][-1]['content'])
visible_text = json.dumps(sample['messages'], sort_keys=True)

print('Prompt version:', sample['prompt_version'])
print('Prompt components:', json.dumps(sample['prompt_components'], indent=2))
print('Calibration demonstrations:', sum(m['role'] == 'assistant' for m in sample['messages']))
print('History events retained:', sample['history_events'])
print('\\nSYSTEM MESSAGE\\n', sample['messages'][0]['content'])
print('\\nCURRENT TRANSACTION\\n', json.dumps(final_payload['current_transaction'], indent=2))
print('\\nENGINEERED HISTORICAL SUMMARY\\n', json.dumps(final_payload['historical_summary'], indent=2))
print('\\nMOST RECENT PRIOR EVENTS\\n', json.dumps(final_payload['strictly_prior_transactions'][-3:], indent=2))

assert 'current_transaction' in final_payload
assert 'historical_summary' in final_payload
assert 'strictly_prior_transactions' in final_payload
assert 'upstream_context' in final_payload
assert 'is_fraud' not in visible_text and 'ground_truth' not in visible_text
"""
        ),
        markdown(
            """
## 4. Leakage and cohort checks

Prompt engineering is invalid if variants see different cases, if future transactions appear in history, or if labels leak into messages. These checks run before model inference.
"""
        ),
        code(
            """
variant_rows = {name: read_jsonl(PROMPT_DIR / f'{name}.jsonl') for name in registry}
reference_ids = [row['transaction_id'] for row in variant_rows['current_only_v0']]

for name, rows in variant_rows.items():
    assert [row['transaction_id'] for row in rows] == reference_ids, f'{name}: cohort/order mismatch'
    assert {row['split'] for row in rows} == {'validation'}, f'{name}: non-validation row found'
    for row in rows:
        rendered = json.dumps(row['messages'], sort_keys=True)
        assert 'ground_truth' not in rendered and 'is_fraud' not in rendered
        payload = json.loads(row['messages'][-1]['content'])
        current_time = pd.Timestamp(payload['current_transaction']['event_time'])
        for event in payload.get('strictly_prior_transactions', []):
            assert pd.Timestamp(event['event_time']) < current_time

print(f'Passed: {len(registry)} variants × {len(reference_ids):,} identical validation rows.')
"""
        ),
        markdown(
            """
## 5. Optional frozen-base-model inference

This step runs `current_only_v0`. The four `03_worker_*.ipynb` notebooks run the other variants independently after all validation prompt files are rendered. Only the new `full_context_v3` worker needs to run when the four earlier outputs already exist. Use one model ID, immutable revision, deterministic decoding, and full validation cohort for every variant. The 16,384-token inference ceiling is a guardrail, not truncation. Progress is printed every 100 transactions; each variant has its own `.partial.jsonl` checkpoint and final Parquet. Keep GPU type consistent if comparing Colab latency across variants.
"""
        ),
        code(
            """
reference_output = OUTPUT_DIR / 'current_only_v0-validation.parquet'
reference_checkpoint = OUTPUT_DIR / 'current_only_v0-validation.partial.jsonl'
if MODEL_REVISION is None and reference_output.exists():
    reference = pd.read_parquet(reference_output, columns=['model', 'revision']).iloc[0]
    if reference['model'] != MODEL_ID:
        raise ValueError('Existing baseline output uses a different model ID.')
    MODEL_REVISION = str(reference['revision'])
elif MODEL_REVISION is None and reference_checkpoint.exists():
    with reference_checkpoint.open(encoding='utf-8') as handle:
        first_line = handle.readline()
    if not first_line:
        raise RuntimeError('Existing baseline checkpoint has no saved rows.')
    reference = json.loads(first_line)
    if reference['model'] != MODEL_ID:
        raise ValueError('Existing baseline checkpoint uses a different model ID.')
    MODEL_REVISION = str(reference['revision'])

if RUN_PROMPT_INFERENCE:
    from huggingface_hub import HfApi
    if MODEL_REVISION is None:
        MODEL_REVISION = HfApi().model_info(MODEL_ID).sha
    if MODEL_REVISION == MODEL_ID or len(MODEL_REVISION) != 40:
        raise ValueError('MODEL_REVISION must be a 40-character Hugging Face commit SHA, not a model ID.')
    assert EVAL_LIMIT == 0, 'Selection requires the complete routed validation cohort.'
    print('Frozen model:', MODEL_ID, MODEL_REVISION)
    if not set(INFERENCE_VARIANTS) <= set(registry):
        raise ValueError(f'Unknown inference variants: {set(INFERENCE_VARIANTS) - set(registry)}')
    for name in INFERENCE_VARIANTS:
        output_path = OUTPUT_DIR / f'{name}-validation.parquet'
        process = subprocess.Popen([
            sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
            '--model', MODEL_ID,
            '--revision', MODEL_REVISION,
            '--prompts', str(PROMPT_DIR / f'{name}.jsonl'),
            '--split', 'validation',
            '--output', str(output_path),
            '--limit', str(EVAL_LIMIT),
            '--max-prompt-length', str(MAX_PROMPT_LENGTH),
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait() != 0:
            raise RuntimeError(f'{name} inference failed; see its traceback above.')
else:
    print('Prompts are ready. Set RUN_PROMPT_INFERENCE=True on a Colab GPU to evaluate them.')
"""
        ),
        markdown(
            """
## 6. Compare behavior and apply the predeclared gates

The primary table reports **population-level** behavior after composing each reviewer with the same router. Conditional reviewer metrics are diagnostic only. Prompt-only sufficiency requires both operational validity and the declared lift over the upstream-only system.
"""
        ),
        code(
            """
population = pd.read_parquet(PREDICTIONS)
assert 'is_fraud' not in population.columns, 'Model-visible predictions must remain label-free.'
population = population.loc[population['split'].eq('validation')].copy()
population['transaction_id'] = population['transaction_id'].astype(str)

# Labels are loaded only for validation scoring, after prompts and model outputs are frozen.
validation_labels = pd.read_parquet(
    CANONICAL_DATA,
    columns=['transaction_id', 'is_fraud'],
)
validation_labels['transaction_id'] = validation_labels['transaction_id'].astype(str)
population = population.merge(
    validation_labels,
    on='transaction_id',
    how='left',
    validate='one_to_one',
)
if population['is_fraud'].isna().any():
    missing_label_count = int(population['is_fraud'].isna().sum())
    raise ValueError(f'Validation labels are missing for {missing_label_count} transactions.')
population['is_fraud'] = population['is_fraud'].astype(int)
output_paths = {name: OUTPUT_DIR / f'{name}-validation.parquet' for name in registry}
missing_outputs = [str(path) for path in output_paths.values() if not path.exists()]

report = None
decision = None
if missing_outputs:
    print('Inference outputs are not complete yet:')
    print('\\n'.join(missing_outputs))
else:
    outputs = {name: pd.read_parquet(path) for name, path in output_paths.items()}
    for name, frame in outputs.items():
        expected = manifest['variants'][name]
        if len(frame) != expected['rows'] or not frame['model'].eq(MODEL_ID).all() or not frame['revision'].eq(MODEL_REVISION).all() or not frame['prompt_sha256'].eq(expected['file_sha256']).all():
            raise ValueError(f'{name}: inference output does not match the frozen model, revision, prompt file, or cohort size')
    report = evaluate_prompt_variants(
        population, outputs, block_at_or_above=BLOCK_AT_OR_ABOVE
    )
    gate_values = yaml.safe_load(GATE_CONFIG.read_text())
    gates = PromptPromotionGates(**gate_values)
    decision = select_prompt_or_recommend_post_training(report, gates)
    report['model'] = {'id': MODEL_ID, 'revision': MODEL_REVISION}
    report['action_policy'] = {'block_at_or_above': BLOCK_AT_OR_ABOVE}
    report['gates'] = gate_values
    report['decision'] = decision
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding='utf-8')

    rows = {'upstream_only': report['upstream_only']}
    for name, result in report['variants'].items():
        rows[name] = {
            **result['population'],
            'parse_success_rate': result['reviewer']['parse_success_rate'],
            'reviewer_roc_auc': result['reviewer'].get('roc_auc'),
            'reviewer_average_precision': result['reviewer']['average_precision'],
            **result['serving'],
        }
    comparison = pd.DataFrame(rows).T
    display(comparison[[
        'precision', 'recall', 'f1', 'dollar_weighted_recall',
        'legitimate_value_decline_rate', 'block_rate',
        'parse_success_rate', 'reviewer_roc_auc', 'reviewer_average_precision',
        'mean_prompt_tokens', 'p95_latency_s',
    ]])
    print(json.dumps(decision, indent=2))
    print('Saved:', REPORT_PATH)
"""
        ),
        code(
            """
if report is not None:
    plot_frame = pd.DataFrame({
        'upstream_only': report['upstream_only'],
        **{name: result['population'] for name, result in report['variants'].items()},
    }).T[['recall', 'f1', 'dollar_weighted_recall']]
    ax = plot_frame.plot(
        kind='barh', figsize=(10, 5), width=0.75,
        color=['#2563EB', '#0F766E', '#D97706'],
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel('Score on the full validation population')
    ax.set_ylabel('')
    ax.set_title('Frozen Qwen weights: population behavior by prompt variant')
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=0.2)
    plt.tight_layout()
    plt.show()
"""
        ),
        markdown(
            """
## 7. Diagnose what changed, not only whether the score moved

A prompt can improve one aggregate metric by moving many legitimate cases upward in risk. The transition matrix pairs the same transactions and reveals how the selected prompt changes risk-level assignments relative to `full_context_v1`.
"""
        ),
        code(
            """
if decision and decision['selected_prompt']:
    selected_name = decision['selected_prompt']
    selected_spec = registry[selected_name]
    selected_evidence = manifest['variants'][selected_name]
    transition = risk_level_transition(outputs['full_context_v1'], outputs[selected_name])
    display(transition)

    selected_behavior = attach_llm_decisions(outputs[selected_name]).merge(
        population[['transaction_id', 'is_fraud']], on='transaction_id', validate='one_to_one'
    )
    display(selected_behavior.groupby('is_fraud').agg(
        rows=('transaction_id', 'size'),
        valid_rate=('llm_valid', 'mean'),
        mean_risk_level=('risk_level', 'mean'),
        block_rate=('llm_block', 'mean'),
    ))
"""
        ),
        markdown(
            """
## 8. Freeze the selected prompt for downstream notebooks

Selection happens on validation only. After selection, re-render the chosen prompt for `train_oof` and `validation` so SFT/GRPO use exactly the same instruction and evidence contract that was evaluated. This cell does not alter model weights or open the test split.
"""
        ),
        code(
            """
if decision and decision['selected_prompt']:
    selected_name = decision['selected_prompt']
    selected_max_tokens = int(outputs[selected_name]['prompt_tokens'].max())
    if selected_max_tokens > 8192:
        raise RuntimeError(
            f'Selected prompt reaches {selected_max_tokens:,} input tokens, but notebooks 05/06 '
            'are configured for 8,192. Shorten and version this prompt, then repeat the '
            'validation comparison before freezing it for training.'
        )
    subprocess.run([
        sys.executable, '-m', 'fraud_detection.cli', 'build-prompts',
        '--config', str(CONFIG),
        '--prompt-variants', str(VARIANT_REGISTRY),
        '--prompt-variant-name', selected_name,
        '--data', str(CANONICAL_DATA),
        '--predictions', str(PREDICTIONS),
        '--output', str(CANONICAL_PROMPTS),
        '--splits', 'train_oof', 'validation',
    ], check=True)
    selected_manifest = {
        'selected_prompt': selected_name,
        'prompt_version': selected_spec['version'],
        'model': {'id': MODEL_ID, 'revision': MODEL_REVISION},
        'selection_splits': manifest['splits'],
        'cohort_sha256': selected_evidence['cohort_sha256'],
        'guidance_sha256': selected_evidence['guidance_sha256'],
        'calibration_sha256': selected_evidence['calibration_sha256'],
        'registry': str(VARIANT_REGISTRY),
        'prompt_variants_manifest': str(PROMPT_DIR / 'manifest.json'),
        'selection_report': str(REPORT_PATH),
        'post_training_recommendation': decision['next_step'],
        'block_at_or_above': BLOCK_AT_OR_ABOVE,
        'calibration_manifest': str(V3_CALIBRATION_MANIFEST),
        'production_prompt_config': {
            'version': selected_spec['version'],
            'target_input_tokens': selected_spec['target_input_tokens'],
            'guidance_path': selected_spec['guidance_path'],
            'calibration_path': selected_spec['calibration_path'],
            'components': selected_spec['components'],
        },
    }
    (CANONICAL_PROMPTS.parent / 'selected_prompt_manifest.json').write_text(
        json.dumps(selected_manifest, indent=2), encoding='utf-8'
    )
    print('Frozen downstream prompt dataset:', CANONICAL_PROMPTS)
    print('Release manifest:', json.dumps(selected_manifest, indent=2))
elif decision is None:
    print('Prompt inference is incomplete; run step 5 and then step 6 before notebooks 05 or 06.')
else:
    print('No prompt passed the promotion gates; inspect decision["gate_failures"] before notebooks 05 or 06.')
"""
        ),
        markdown(
            """
## Decision: do we still need post-training?

**No—not automatically.** If the frozen base model plus the selected prompt clears the quality, parse, false-positive/value-decline, token, and serving gates, freeze the prompt and skip post-training whose only purpose is quality improvement. Continue with shadow/canary evaluation and production latency testing.

Post-training remains a separate experiment when one of these is true:

- the best valid prompt still misses the predeclared population-quality lift;
- a smaller/self-hosted model must match a larger teacher for cost, latency, privacy, or model ownership;
- format reliability or domain calibration remains inadequate after prompt repair.

If post-training is justified, keep the selected prompt fixed and proceed:

1. Use only `train_oof` prompt rows for GRPO/SFT optimization.
2. Use validation rows for checkpoint selection and early stopping.
3. Keep the selected Qwen model and revision, prompt version, reward definition, parser, router, and deterministic policy in the experiment card.
4. Run notebook 06 for the canonical GRPO/LoRA experiment; notebook 05 contains SFT/DPO ablations.
5. Merge the selected adapter, then open the test split once in notebook 07.
6. Compare the post-trained model against both upstream-only and **base Qwen with the selected prompt**. This isolates the benefit of weight updates from the benefit of prompt engineering.

Prompt engineering can change model behavior without training because it changes the evidence, task definition, examples, and decision rubric presented at inference time. It cannot create knowledge absent from the model/evidence, guarantee robustness, or replace outcome-based validation.

The selected manifest contains a `production_prompt_config` fragment with the
version, paths, components, and source hashes expected by `configs/production.yaml`.
Promote that fragment only after review; a notebook selection does not silently
change a live service configuration.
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
            "language_info": {"name": "python", "version": "3"},
            "colab": {"name": "03_prompt_engineering.ipynb", "provenance": []},
        },
    )
    nbf.write(notebook, ROOT / "notebooks/03_prompt_engineering.ipynb")


def update_test_notebook() -> None:
    path = ROOT / "notebooks/07_frozen_evaluation.ipynb"
    notebook = nbf.read(path, as_version=4)
    frozen_benchmark_suffix = (
        ", and the [frozen benchmark protocol](../docs/benchmark-protocol.md)"
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        frozen_benchmark_suffix, ""
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "fixed prompt/parser/policy",
        "the validation-selected prompt from notebook 03, fixed parser/policy",
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "and the validation-selected merged GRPO export from notebook 06. Replace `SELECTED_HF_EXPORT` before enabling inference.",
        "and, only when notebook 03 justified post-training, the validation-selected merged GRPO export from notebook 06. Replace `SELECTED_HF_EXPORT` before enabling inference when GRPO is included.",
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "one base and one GRPO response Parquet",
        "one base response Parquet and, conditionally, one GRPO response Parquet",
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "the project [evaluation protocol](../docs/evaluation-protocol.md)",
        "the project [evaluation protocol](../docs/evaluation-protocol.md), and the "
        "[frozen benchmark protocol](../docs/benchmark-protocol.md)",
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "the frozen test population/router from the upstream bundle",
        "the verified benchmark from notebook 04",
    )
    notebook.cells[3].source = """from google.colab import drive

drive.mount('/content/drive')
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path('/content/agent-augmented-fraud-detection')
DRIVE_ROOT = Path('/content/drive/MyDrive/fraud-detection-reproduction')
subprocess.run([sys.executable, '-m', 'pip', 'install', str(PROJECT_ROOT)], check=True)

BASELINE = DRIVE_ROOT / 'artifacts/traditional/public'
CANONICAL_DATA = DRIVE_ROOT / 'data/canonical/ieee-cis-vesta-v1.parquet'
BENCHMARK_DIR = DRIVE_ROOT / 'artifacts/benchmark/contextual-fraud-review-v1'
verification = subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'verify-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR),
], check=True, capture_output=True, text=True)
print(verification.stdout)

benchmark_manifest = json.loads((BENCHMARK_DIR / 'benchmark_manifest.json').read_text())
population = pd.read_parquet(BENCHMARK_DIR / 'population.parquet')
population = population.loc[population.split.eq('test')].copy()
assert 'is_fraud' not in population.columns
print('Sealed test rows:', len(population), 'review rows:', population.route_action.eq('review').sum())"""
    notebook.cells[5].source = """RUN_TEST_INFERENCE = False
PROMPTS = DRIVE_ROOT / 'data/processed/test_review_prompts.jsonl'
PROMPT_SELECTION_REPORT = DRIVE_ROOT / 'reports/prompt-engineering-v3-validation.json'
SELECTED_PROMPT_MANIFEST = DRIVE_ROOT / 'data/processed/selected_prompt_manifest.json'
PROMPT_VARIANTS = PROJECT_ROOT / 'configs/prompt/experiment_variants.yaml'
prompt_report = (
    json.loads(PROMPT_SELECTION_REPORT.read_text())
    if PROMPT_SELECTION_REPORT.exists()
    else None
)
selected_prompt = json.loads(SELECTED_PROMPT_MANIFEST.read_text())
if RUN_TEST_INFERENCE:
    assert prompt_report is not None, 'Run notebook 03 before opening test.'
    SELECTED_PROMPT_VARIANT = prompt_report['decision']['selected_prompt']
    assert SELECTED_PROMPT_VARIANT, 'Notebook 03 must select and freeze a prompt first.'
    subprocess.run([
        sys.executable, '-m', 'fraud_detection.cli', 'build-prompts',
        '--config', str(PROJECT_ROOT / 'configs/base.yaml'),
        '--prompt-variants', str(PROMPT_VARIANTS),
        '--prompt-variant-name', SELECTED_PROMPT_VARIANT,
        '--data', str(CANONICAL_DATA),
        '--predictions', str(BASELINE / 'review_predictions.parquet'),
        '--output', str(PROMPTS), '--splits', 'test',
    ], check=True)

model_runs = {
    'qwen_base_selected_prompt': (
        selected_prompt['model']['id'],
        selected_prompt['model']['revision'],
        DRIVE_ROOT / 'artifacts/qwen-base/test.parquet',
    ),
}
if (
    prompt_report is not None
    and prompt_report['decision']['next_step']
    == 'run_post_training_experiment_with_the_selected_prompt'
):
    model_runs['qwen_grpo_selected_prompt'] = (
        str(DRIVE_ROOT / 'artifacts/qwen-grpo/merged/SELECTED_HF_EXPORT'),
        'main',
        DRIVE_ROOT / 'artifacts/qwen-grpo/test.parquet',
    )

if RUN_TEST_INFERENCE:
    for name, (model_path, revision, output_path) in model_runs.items():
        print('Evaluating', name)
        subprocess.run([sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                        '--model', model_path, '--revision', revision, '--prompts', str(PROMPTS),
                        '--split', 'test', '--output', str(output_path)], check=True)
else:
    print('Test remains closed. Freeze the experiment card, then enable this cell once.')"""
    notebook.cells[6].source = """## 2. Register reviewer outputs without opening labels

Each Parquet file must contain one row for every frozen review transaction and the raw response, token count, and latency. The benchmark scorer ignores any label copied into a model-output file and joins truth from the sealed evaluator artifact."""
    notebook.cells[7].source = """output_files = {
    name: path for name, (_, _, path) in model_runs.items()
}
OPTIONAL_SFT = DRIVE_ROOT / 'artifacts/qwen-sft-ablation/test.parquet'
if OPTIONAL_SFT.exists():
    output_files['qwen_sft_selected_prompt'] = OPTIONAL_SFT
missing = [str(path) for path in output_files.values() if not path.exists()]
if missing:
    raise FileNotFoundError('Generate the frozen test outputs first:\\n' + '\\n'.join(missing))
print({name: str(path) for name, path in output_files.items()})"""
    notebook.cells[8].source = """## 3. Open and score the frozen test once

This is the only cell that opens `labels_test.parquet`. The scorer verifies every artifact hash, requires the exact review IDs, recombines each reviewer with upstream allow/block decisions, evaluates the full population, applies the declared gates, runs the paired customer bootstrap, and writes a one-time access record with output hashes. A second test score is refused; changing the systems requires a new benchmark version.

`upstream_only` is the causal comparator for the added reviewer: upstream blocks remain blocks and review cases use the declared allow fallback. A separate traditional-score analysis may be reported, but it is not allowed to replace this frozen incremental comparison."""
    notebook.cells[9].source = """report_path = DRIVE_ROOT / 'reports/frozen_test_scorecard.json'
command = [
    sys.executable, '-m', 'fraud_detection.cli', 'score-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR),
    '--split', 'test', '--unseal-test',
    '--output', str(report_path),
]
for name, path in output_files.items():
    command.extend(['--system', f'{name}={path}'])
subprocess.run(command, check=True)
scorecard = json.loads(report_path.read_text())
print('Scorecard:', report_path)
print('Test access log:', BENCHMARK_DIR / 'test_access_log.jsonl')"""
    notebook.cells[10].source = """## 4. Inspect and visualize end-to-end outcomes

The primary table is `population`. It compares `upstream_only` and each composed
Agent system on exactly the same full test population. `reviewer` metrics are
conditional diagnostics and must not be presented as end-to-end performance.
Accuracy is included for completeness, but fraud is imbalanced, so promotion is
governed by recall/value recall, false positives, and the declared guardrails."""
    notebook.cells[11].source = """population_rows = {'upstream_only': scorecard['upstream_only']}
conditional_rows = {}
serving_rows = {}
for name, result in scorecard['variants'].items():
    population_rows[name] = result['population']
    conditional_rows[name] = result['reviewer']
    serving_rows[name] = result['serving']

display(pd.DataFrame(population_rows).T)
display(pd.DataFrame(conditional_rows).T)
display(pd.DataFrame(serving_rows).T)
display(pd.DataFrame(scorecard['gate_results']).T)"""
    notebook.cells[12].source = """## 5. Inspect paired uncertainty and preserve the immutable scorecard

The confidence interval is built from paired customer-level bootstrap samples. A median lift is not enough: report its interval and every guardrail. The saved JSON already contains the benchmark-manifest hash needed to trace the result."""
    notebook.cells[13].source = """intervals = pd.DataFrame(scorecard['uncertainty']['absolute_intervals'])
display(intervals)

delta_key = 'dollar_weighted_recall_delta_vs_upstream'
display(pd.DataFrame(scorecard['uncertainty'][delta_key]).T)
print('Benchmark manifest SHA256:', scorecard['benchmark']['manifest_sha256'])
print('Final scorecard:', report_path)"""
    notebook.cells[14].source = """## Interpretation gate

The LLM layer passes only if it improves the predeclared full-population objective and every customer-harm, review-volume, format, token, and declared serving guardrail passes. Read the paired lift interval as well as the point estimate. If no reviewer passes, preserving `upstream_only` is a valid result—not a failed reproduction."""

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
    nbf.write(notebook, path)


def update_training_notebooks() -> None:
    sft_path = ROOT / "notebooks/05_sft_dpo.ipynb"
    sft = nbf.read(sft_path, as_version=4)
    benchmark_suffix = " and [benchmark protocol](../docs/benchmark-protocol.md)"
    sft.cells[1].source = sft.cells[1].source.replace(benchmark_suffix, "")
    sft.cells[1].source = sft.cells[1].source.replace(
        "notebook 02's frozen `review_prompts.jsonl`",
        "notebook 03's validation-selected `review_prompts.jsonl`",
    )
    setup_addition = """
PROMPT_SELECTION_REPORT = DRIVE_ROOT / 'reports/prompt-engineering-v3-validation.json'
SELECTED_PROMPT_MANIFEST = DRIVE_ROOT / 'data/processed/selected_prompt_manifest.json'
assert PROMPT_SELECTION_REPORT.exists(), 'Run notebook 03 and select a prompt first.'
assert SELECTED_PROMPT_MANIFEST.exists(), 'Notebook 03 did not freeze the selected prompt.'
prompt_selection = json.loads(PROMPT_SELECTION_REPORT.read_text())['decision']
print('Prompt decision:', json.dumps(prompt_selection, indent=2))
""".strip()
    if "PROMPT_SELECTION_REPORT" not in sft.cells[3].source:
        sft.cells[3].source += "\n" + setup_addition
    benchmark_addition = """
BENCHMARK_DIR = DRIVE_ROOT / 'artifacts/benchmark/contextual-fraud-review-v1'
subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'verify-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR),
], check=True)
selected_prompt_manifest = json.loads(SELECTED_PROMPT_MANIFEST.read_text())
MODEL_ID = selected_prompt_manifest['model']['id']
MODEL_REVISION = selected_prompt_manifest['model']['revision']
print('Frozen model:', MODEL_ID, MODEL_REVISION)
""".strip()
    if "BENCHMARK_DIR" not in sft.cells[3].source:
        sft.cells[3].source += "\n" + benchmark_addition
    sft.cells[3].source = sft.cells[3].source.replace(
        "MODEL_REVISION = 'main'  # replace with a commit hash for a formal run",
        "MODEL_REVISION = None  # loaded from notebook 03's frozen manifest below",
    )
    sft.cells[7].source = sft.cells[7].source.replace(
        "def score_frame(source, limit=None):",
        "def score_frame(source, limit=None, *, output_model=MODEL_ID, output_revision=MODEL_REVISION):",
    )
    sft.cells[7].source = sft.cells[7].source.replace(
        "'prompt_tokens': prompt_tokens})",
        "'prompt_tokens': prompt_tokens, 'prompt_version': row.prompt_version,\n"
        "                     'model': output_model, 'revision': output_revision})",
    )
    sft.cells[1].source = sft.cells[1].source.replace(
        "the project [evaluation protocol](../docs/evaluation-protocol.md)",
        "the project [evaluation protocol](../docs/evaluation-protocol.md) and "
        "[benchmark protocol](../docs/benchmark-protocol.md)",
    )
    if "RUN_SFT_ABLATION" not in sft.cells[9].source:
        original = sft.cells[9].source
        sft.cells[9].source = (
            "RUN_SFT_ABLATION = False\n"
            "if RUN_SFT_ABLATION:\n"
            + indent(original, "    ")
            + "\nelse:\n"
            + "    print('SFT skipped. Enable only as a declared ablation.')"
        )
    if "if RUN_SFT_ABLATION:" not in sft.cells[11].source:
        original = sft.cells[11].source
        sft.cells[11].source = (
            "if RUN_SFT_ABLATION:\n"
            + indent(original, "    ")
            + "\nelse:\n"
            + "    print('No SFT output to compare; the selected-prompt base result remains the comparator.')"
        )
    sft.cells[11].source = sft.cells[11].source.replace(
        "sft_outputs = score_frame(val_frame, EVAL_LIMIT)",
        "sft_outputs = score_frame(\n"
        "        val_frame, EVAL_LIMIT, output_model=str(SFT_DIR / 'adapter'),\n"
        "        output_revision='local-adapter',\n"
        "    )",
    )
    if "RUN_SFT_ABLATION=False" not in sft.cells[8].source:
        sft.cells[8].source = sft.cells[8].source.replace(
            "This is a supervised ablation",
            "Leave `RUN_SFT_ABLATION=False` unless this comparison is explicitly required. This is a supervised ablation",
        )
    validation_score_addition = """

validation_outputs = {
    'qwen_base_selected_prompt': SFT_DIR / 'validation_zero_shot.parquet',
}
if RUN_SFT_ABLATION:
    validation_outputs['qwen_sft_selected_prompt'] = SFT_DIR / 'validation_sft.parquet'

validation_report = DRIVE_ROOT / 'reports/frozen_validation_base_sft_scorecard.json'
command = [
    sys.executable, '-m', 'fraud_detection.cli', 'score-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR), '--split', 'validation',
    '--output', str(validation_report),
]
for name, path in validation_outputs.items():
    command.extend(['--system', f'{name}={path}'])
subprocess.run(command, check=True)
validation_scorecard = json.loads(validation_report.read_text())
display(pd.DataFrame(validation_scorecard['gate_results']).T)
print('Full-population validation scorecard:', validation_report)
""".rstrip()
    if "frozen_validation_base_sft_scorecard" not in sft.cells[11].source:
        sft.cells[11].source += validation_score_addition
    nbf.write(sft, sft_path)

    grpo_path = ROOT / "notebooks/06_rlvr_grpo.ipynb"
    grpo = nbf.read(grpo_path, as_version=4)
    grpo.cells[1].source = grpo.cells[1].source.replace(
        "notebook 02's frozen prompts",
        "notebook 03's selected, frozen prompts",
    )
    grpo_addition = """
PROMPT_SELECTION_REPORT = DRIVE_ROOT / 'reports/prompt-engineering-v3-validation.json'
assert PROMPT_SELECTION_REPORT.exists(), 'Run notebook 03 before post-training.'
prompt_decision = json.loads(PROMPT_SELECTION_REPORT.read_text())['decision']
assert prompt_decision['next_step'] == 'run_post_training_experiment_with_the_selected_prompt', (
    f"Notebook 03 recommends {prompt_decision['next_step']!r}; do not start GRPO."
)
print('Post-training is justified by the frozen validation decision for:',
      prompt_decision['selected_prompt'])
""".strip()
    if "PROMPT_SELECTION_REPORT" not in grpo.cells[2].source:
        grpo.cells[2].source += "\n" + grpo_addition
    grpo_benchmark_addition = """
subprocess.run([sys.executable, '-m', 'pip', 'install', str(PROJECT_ROOT)], check=True)
BENCHMARK_DIR = DRIVE_ROOT / 'artifacts/benchmark/contextual-fraud-review-v1'
subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'verify-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR),
], check=True)
SELECTED_PROMPT_MANIFEST = DRIVE_ROOT / 'data/processed/selected_prompt_manifest.json'
selected_prompt_manifest = json.loads(SELECTED_PROMPT_MANIFEST.read_text())
MODEL_ID = selected_prompt_manifest['model']['id']
MODEL_REVISION = selected_prompt_manifest['model']['revision']
print('Frozen base:', MODEL_ID, MODEL_REVISION)
""".strip()
    if "BENCHMARK_DIR" not in grpo.cells[2].source:
        grpo.cells[2].source += "\n" + grpo_benchmark_addition
    grpo.cells[1].source = grpo.cells[1].source.replace(
        "and [launcher](../skyrl_recipe/run_grpo.sh)",
        "and [launcher](../skyrl_recipe/run_grpo.sh). The experiment is governed by the "
        "[frozen benchmark protocol](../docs/benchmark-protocol.md)",
    )
    grpo.cells[10].source = grpo.cells[10].source.replace(
        "MODEL_ID = 'Qwen/Qwen3.5-9B'", "MODEL_ID = selected_prompt_manifest['model']['id']"
    )
    grpo_validation_cell = nbf.v4.new_code_cell(
        """RUN_GRPO_VALIDATION = False
SELECTED_HF_EXPORT = GRPO_DIR / 'merged/SELECTED_HF_EXPORT'
GRPO_VALIDATION = GRPO_DIR / 'validation.parquet'
BASE_VALIDATION = DRIVE_ROOT / 'artifacts/qwen-sft-ablation/validation_zero_shot.parquet'

if RUN_GRPO_VALIDATION:
    assert SELECTED_HF_EXPORT.exists(), 'Select and merge a validation checkpoint first.'
    subprocess.run([
        sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
        '--model', str(SELECTED_HF_EXPORT), '--revision', 'main',
        '--prompts', str(PROMPTS), '--split', 'validation',
        '--output', str(GRPO_VALIDATION),
    ], check=True)
    report_path = DRIVE_ROOT / 'reports/frozen_validation_grpo_scorecard.json'
    subprocess.run([
        sys.executable, '-m', 'fraud_detection.cli', 'score-benchmark',
        '--benchmark-dir', str(BENCHMARK_DIR), '--split', 'validation',
        '--system', f'qwen_base_selected_prompt={BASE_VALIDATION}',
        '--system', f'qwen_grpo_selected_prompt={GRPO_VALIDATION}',
        '--output', str(report_path),
    ], check=True)
    scorecard = json.loads(report_path.read_text())
    display(pd.DataFrame(scorecard['gate_results']).T)
    print('Frozen validation comparison:', report_path)
else:
    print('After training, set RUN_GRPO_VALIDATION=True to run the frozen benchmark.')"""
    )
    if not any("RUN_GRPO_VALIDATION" in cell.source for cell in grpo.cells):
        grpo.cells.append(grpo_validation_cell)
    grpo.cells[2].source = grpo.cells[2].source.replace(
        "'Complete notebooks 02 and 03 first.'",
        "'Complete notebook 03 and freeze its selected prompt first.'",
    )
    nbf.write(grpo, grpo_path)


if __name__ == "__main__":
    build_prompt_notebook()
    update_training_notebooks()
    update_test_notebook()
    normalize_all(ROOT)
