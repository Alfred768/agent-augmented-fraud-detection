from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "notebooks" / "baf"


def markdown(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": dedent(source).strip().splitlines(keepends=True),
    }


def notebook(cells: list[dict[str, Any]], *, accelerator: str | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    }
    if accelerator:
        metadata["accelerator"] = accelerator
        metadata["colab"] = {"gpuType": accelerator}
    return {
        "cells": cells,
        "metadata": metadata,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


BOOTSTRAP = r"""
from google.colab import drive
drive.mount('/content/drive')

import importlib
import signal
import subprocess
import sys
from pathlib import Path

REPO_URL = 'https://github.com/Alfred768/agent-augmented-fraud-detection.git'
PROJECT_ROOT = Path('/content/agent-augmented-fraud-detection')
DRIVE_ROOT = Path('/content/drive/MyDrive/fraud-detection-reproduction')
BAF_ROOT = DRIVE_ROOT / 'baf'
BAF_EXPERIMENT_ID = 'baf-v1-r30-b005'
RUN_ROOT = BAF_ROOT / 'runs' / BAF_EXPERIMENT_ID

if (PROJECT_ROOT / '.git').exists():
    subprocess.run(['git', '-C', str(PROJECT_ROOT), 'pull', '--ff-only'], check=True)
elif PROJECT_ROOT.exists():
    raise RuntimeError(f'{PROJECT_ROOT} exists but is not a Git repository')
else:
    subprocess.run(['git', 'clone', REPO_URL, str(PROJECT_ROOT)], check=True)

subprocess.run(
    [sys.executable, '-m', 'pip', 'install', f'{PROJECT_ROOT}{INSTALL_EXTRA}'],
    check=True,
)
import yaml

source_root = str(PROJECT_ROOT / 'src')
if source_root not in sys.path:
    sys.path.insert(0, source_root)
importlib.invalidate_caches()

BAF_CONFIG_PATH = PROJECT_ROOT / 'configs/baf/base.yaml'
BAF_CONFIG = yaml.safe_load(BAF_CONFIG_PATH.read_text())
INFERENCE_BATCH_SIZE = int(BAF_CONFIG['inference']['batch_size'])
INFERENCE_CHECKPOINT_EVERY = int(BAF_CONFIG['inference']['checkpoint_every'])
INFERENCE_PROGRESS_EVERY = int(BAF_CONFIG['inference']['progress_every'])

def run_streaming(command, *, cwd):
    # Stream a child process into Colab and forward interrupts for clean checkpoints.
    print('Running:', ' '.join(map(str, command)), flush=True)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end='', flush=True)
    except KeyboardInterrupt:
        print('Interrupt received; asking child process to flush and stop...', flush=True)
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=10)
        raise
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)

for relative in ['data/raw', 'data/canonical', 'upstream', 'prompts', 'base',
                 'sft', 'grpo', 'reports', 'manifests']:
    (BAF_ROOT / relative).mkdir(parents=True, exist_ok=True)
for relative in ['prompts', 'base', 'sft', 'grpo', 'reports', 'manifests']:
    (RUN_ROOT / relative).mkdir(parents=True, exist_ok=True)

GIT_COMMIT = subprocess.check_output(
    ['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True
).strip()
print('Commit:', GIT_COMMIT)
print('Persistent BAF workspace:', BAF_ROOT)
print('Experiment workspace:', RUN_ROOT)
print('Inference batch size:', INFERENCE_BATCH_SIZE)
print('Checkpoint every rows:', INFERENCE_CHECKPOINT_EVERY)
print('Progress every rows:', INFERENCE_PROGRESS_EVERY)
"""


def bootstrap(extra: str) -> dict[str, Any]:
    return code(f"INSTALL_EXTRA = {extra!r}\n" + BOOTSTRAP)


def write_notebook(name: str, value: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    print(path.relative_to(ROOT))


def build_prepare() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 01 — Prepare Feedzai BAF Base

                **Outcome:** a validated canonical Parquet with one immutable `application_id`,
                temporal month, label, and all 29 non-constant decision fields. Use a CPU runtime.

                This is the sole main dataset. It is an application-fraud task, not a transaction
                history task. `fraud_bool`, `month`, and constant `device_fraud_count` are never
                model-visible evidence.
                """
            ),
            markdown(
                """
                ## Fresh-runtime rule

                Every notebook is independently runnable. After Colab releases variables, start at
                the first setup cell of the notebook you want to run. Durable artifacts live under
                `MyDrive/fraud-detection-reproduction/baf`; Python variables do not.
                """
            ),
            bootstrap("[dev,data]"),
            code(
                """
                import json
                import subprocess
                import sys
                from pathlib import Path

                RAW = BAF_ROOT / 'data/raw/Base.csv'
                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'

                # Download once. If Kaggle authentication is unavailable, manually place Base.csv
                # at RAW and rerun from this cell.
                if not RAW.exists():
                    archive_dir = RAW.parent
                    subprocess.run(
                        [sys.executable, '-m', 'kaggle', 'datasets', 'download',
                         '-d', 'sgpjesus/bank-account-fraud-dataset-neurips-2022',
                         '-p', str(archive_dir), '--unzip'],
                        check=True,
                    )
                    candidates = list(archive_dir.rglob('Base.csv'))
                    if len(candidates) != 1:
                        raise FileNotFoundError(
                            f'Expected one Base.csv under {archive_dir}; found {candidates}'
                        )
                    if candidates[0] != RAW:
                        candidates[0].replace(RAW)

                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli', 'canonicalize-baf',
                     '--input', str(RAW), '--output', str(CANONICAL)],
                    cwd=PROJECT_ROOT, check=True,
                )
                print('Canonical:', CANONICAL)
                """
            ),
            code(
                """
                import pandas as pd
                from fraud_detection.baf.data import baf_feature_schema, baf_report

                applications = pd.read_parquet(CANONICAL)
                report = baf_report(applications)
                print(report)
                print(json.dumps(baf_feature_schema(), indent=2))
                display(applications.head())
                assert report.rows == 1_000_000
                assert report.first_month == 0 and report.last_month == 7
                assert report.columns == 32  # id + month + label + 29 decision fields
                """
            ),
            markdown(
                """
                **Stop gate:** do not continue unless row count, months, both classes, finite numeric
                fields, non-null categorical fields, and constant-zero exclusion all pass.

                **Next:** run `02_upstream_and_router.ipynb`. No GPU is needed yet.
                """
            ),
        ]
    )


def build_upstream() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 02 — Frozen LightGBM and review-capacity frontier

                **Outcome:** the frozen `balanced_reference_raw_frozen` LightGBM, calibrated probabilities,
                forward OOF scores, and a month-6 operating frontier across review capacity and
                legitimate-decline budgets. Use CPU; a GPU does not reduce the main cost
                meaningfully here.

                Forward OOF months 2–5 measure temporal stability and supply later fine-tuning rows.
                The model is fitted on months 0–4 and calibrated on month 5. The completed ablation
                showed that engineered features did not improve month-6 coverage, AP, or ROC-AUC,
                so the raw 29-field champion is now frozen. Month 7 remains sealed.

                The upstream block policy may decline at most 0.5% of legitimate applications. The
                remaining 0.5 percentage points of the final 1% gate are reserved for LLM review.
                The frozen primary policy routes 30% of applications to review. Diagnostic rows vary
                review capacity from 10% to 30% and also show the 1% upstream boundary; they are
                sensitivity analysis and do not silently change the primary policy.
                """
            ),
            bootstrap("[dev]"),
            code(
                """
                import json
                import subprocess
                import sys

                import pandas as pd

                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'
                ARTIFACTS = BAF_ROOT / 'upstream'
                CONFIG = PROJECT_ROOT / 'configs/baf/base.yaml'
                assert CANONICAL.exists(), 'Run BAF notebook 01 first.'

                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli', 'train-baf-upstream',
                     '--config', str(CONFIG), '--data', str(CANONICAL),
                     '--artifacts-dir', str(ARTIFACTS)],
                    cwd=PROJECT_ROOT, check=True,
                )
                report = json.loads((ARTIFACTS / 'metrics.json').read_text())
                candidate_table = pd.DataFrame([
                    {
                        'candidate': item['name'],
                        'feature_set': item['config'].get('feature_set', 'engineered'),
                        'eligible': item['selection_eligible'],
                        'validation_fraud_coverage': (
                            item['validation']['fraud_block_or_review_coverage']
                        ),
                        'validation_fraud_allow_rate': item['validation']['fraud_allow_rate'],
                        'validation_ap': item['validation']['average_precision'],
                        'validation_roc_auc': item['validation']['roc_auc'],
                        'oof_fraud_coverage': item['oof']['fraud_block_or_review_coverage'],
                        'oof_worst_month_coverage': item['oof']['worst_month_fraud_coverage'],
                        'oof_ap': item['oof']['average_precision'],
                        'oof_roc_auc': item['oof']['roc_auc'],
                    }
                    for item in report['candidate_selection']
                ]).sort_values(
                    ['validation_fraud_coverage', 'validation_ap',
                     'oof_worst_month_coverage', 'validation_roc_auc'],
                    ascending=False,
                )
                print('Selected candidate:', report['selected_upstream_config']['name'])
                print('Selected feature count:', len(report['selected_feature_columns']))
                print('Engineered feature count:', (
                    len(report['selected_feature_columns']) - len(report['raw_feature_columns'])
                ))
                display(candidate_table.style.format('{:.4%}', subset=[
                    'validation_fraud_coverage', 'validation_fraud_allow_rate',
                    'oof_fraud_coverage', 'oof_worst_month_coverage',
                ]).format('{:.6f}', subset=[
                    'validation_ap', 'validation_roc_auc', 'oof_ap', 'oof_roc_auc',
                ]))
                importance = pd.DataFrame(report['selected_feature_importance']).head(20)
                display(importance.style.format({'gain_share': '{:.2%}'}))
                missing_rates = pd.Series(
                    report['selected_feature_missing_rates'], name='missing_rate'
                ).sort_values(ascending=False)
                if not missing_rates.empty:
                    display(missing_rates.to_frame().style.format('{:.2%}'))
                """
            ),
            code(
                """
                import pandas as pd
                from sklearn.metrics import average_precision_score, roc_auc_score

                applications = pd.read_parquet(CANONICAL, columns=['application_id', 'is_fraud'])
                predictions = pd.read_parquet(ARTIFACTS / 'review_predictions.parquet')
                validation = predictions.loc[predictions.split.eq('validation')].merge(
                    applications, on='application_id', validate='one_to_one'
                )
                display(validation.route_action.value_counts(normalize=True).rename('share'))
                print(json.dumps(report['validation_routing'], indent=2))
                print('Validation ROC-AUC:', roc_auc_score(validation.is_fraud,
                                                           validation.upstream_score))
                print('Validation AP:', average_precision_score(validation.is_fraud,
                                                                validation.upstream_score))
                routing_frontier = pd.DataFrame(report['validation_routing_frontier']).sort_values(
                    ['maximum_legitimate_decline_rate', 'target_review_rate']
                )
                frontier_columns = [
                    'target_review_rate',
                    'review_rate',
                    'maximum_legitimate_decline_rate',
                    'upstream_legitimate_decline_rate',
                    'fraud_block_recall',
                    'fraud_review_coverage',
                    'fraud_block_or_review_coverage',
                    'fraud_allow_rate',
                    'composite_fnr_at_reviewer_recall_80pct',
                    'composite_fnr_at_reviewer_recall_90pct',
                    'best_case_composite_fnr',
                ]
                display(routing_frontier[frontier_columns].style.format('{:.4%}'))

                import matplotlib.pyplot as plt

                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
                for budget, group in routing_frontier.groupby(
                    'maximum_legitimate_decline_rate', sort=True
                ):
                    axes[0].plot(
                        group.review_rate * 100,
                        group.fraud_allow_rate * 100,
                        marker='o',
                        label=f'Upstream legit decline budget {budget:.2%}',
                    )
                axes[0].set_title('Irrecoverable upstream fraud allow rate')
                axes[0].set_ylabel('Fraud directly allowed (%)')

                primary_frontier = routing_frontier.loc[
                    routing_frontier.maximum_legitimate_decline_rate.eq(0.005)
                ]
                for column, label in {
                    'best_case_composite_fnr': 'Perfect reviewer',
                    'composite_fnr_at_reviewer_recall_90pct': 'Reviewer recall 90%',
                    'composite_fnr_at_reviewer_recall_80pct': 'Reviewer recall 80%',
                }.items():
                    axes[1].plot(
                        primary_frontier.review_rate * 100,
                        primary_frontier[column] * 100,
                        marker='o',
                        label=label,
                    )
                axes[1].set_title('Composite FNR under the primary 0.5% budget')
                axes[1].set_ylabel('Composite false-negative rate (%)')
                for axis in axes:
                    axis.axvline(
                        30.0,
                        color='black',
                        linestyle='--',
                        linewidth=1.2,
                        alpha=0.75,
                        label='Frozen primary review rate',
                    )
                    axis.set_xlabel('Applications routed to review (%)')
                    axis.grid(alpha=0.2)
                    axis.legend()
                plt.tight_layout()
                plt.show()

                assert set(routing_frontier.target_review_rate) == {
                    0.10, 0.15, 0.20, 0.25, 0.30
                }
                assert all(
                    group.sort_values('target_review_rate').fraud_allow_rate.is_monotonic_decreasing
                    for _, group in routing_frontier.groupby(
                        'maximum_legitimate_decline_rate'
                    )
                )
                assert 0.28 <= validation.route_action.eq('review').mean() <= 0.32
                assert validation.route_action.eq('block').any()
                routing = report['validation_routing']
                assert routing['upstream_legitimate_decline_rate'] <= 0.005
                assert abs(
                    routing['fraud_block_or_review_coverage'] + routing['fraud_allow_rate'] - 1.0
                ) < 1e-9
                assert not predictions.loc[predictions.split.eq('test')].empty
                """
            ),
            markdown(
                """
                Scores at or above the calibrated threshold are terminal `block` decisions.
                `review` is the approximately 30% immediately below that threshold by logit margin;
                it is not a random sample. Test labels were not used to fit the model, calibrator,
                threshold, or margin.

                `fraud_allow_rate` is the irrecoverable upstream false-negative share. The primary
                30% review policy was selected because, under the 0.5% upstream legitimate-decline
                budget, it reduces this floor from 32.34% at 10% review to 10.07%, while preserving
                the remaining 0.5 percentage points of the final gate for LLM false positives.

                **Artifact boundary:** rerunning this notebook changes the review cohort and its hash.
                Do not reuse prompt or inference artifacts created from the earlier 10% cohort.

                **Next:** after this notebook succeeds, run notebook 03 to freeze prompts for the new
                30% cohort and perform base-model inference.
                """
            ),
        ]
    )


def build_base() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 03 — Freeze the prompt and run the 4B base reviewer

                **Outcome:** one hashed `baf-application-review-v1` prompt dataset and a full
                natural-prevalence validation inference from frozen Qwen3.5-4B weights.

                Use a T4. The model loads in 4-bit NF4 with FP16 compute. This notebook does not
                change weights and does not render or score test. It renders and infers only the
                30% validation rows already marked `review`; upstream allow/block rows never reach
                Qwen. Balanced train-OOF prompts are rendered later in notebooks 04/05.
                """
            ),
            bootstrap("[dev,llm]"),
            code(
                """
                import json
                import subprocess
                import sys
                import torch
                from huggingface_hub import model_info

                assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
                print(torch.cuda.get_device_name(0))

                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'
                PREDICTIONS = BAF_ROOT / 'upstream/review_predictions.parquet'
                PROMPTS = RUN_ROOT / 'prompts/validation_review_prompts.jsonl'
                CONFIG = BAF_CONFIG_PATH
                MODEL_ID = 'Qwen/Qwen3.5-4B'
                MODEL_REVISION = model_info(MODEL_ID).sha
                (RUN_ROOT / 'manifests/model_revision.json').write_text(json.dumps({
                    'model_id': MODEL_ID, 'revision': MODEL_REVISION,
                    'repository_commit': GIT_COMMIT,
                    'inference_batch_size': INFERENCE_BATCH_SIZE,
                }, indent=2))
                print('Pinned model:', MODEL_ID, MODEL_REVISION)

                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli', 'build-baf-prompts',
                     '--config', str(CONFIG), '--data', str(CANONICAL),
                     '--predictions', str(PREDICTIONS), '--output', str(PROMPTS),
                     '--splits', 'validation'],
                    cwd=PROJECT_ROOT, check=True,
                )
                """
            ),
            code(
                """
                import pandas as pd

                records = [json.loads(line) for line in PROMPTS.read_text().splitlines() if line]
                prompt_frame = pd.DataFrame(records)
                assert set(prompt_frame.split) == {'validation'}
                assert prompt_frame.template_sha256.nunique() == 1
                assert prompt_frame.schema_sha256.nunique() == 1
                assert prompt_frame.approximate_tokens.max() <= 2048
                sample = records[0]
                print(sample['messages'][0]['content'])
                print(json.dumps(json.loads(sample['messages'][1]['content']), indent=2))
                display(prompt_frame.groupby('split').agg(rows=('application_id', 'size'),
                                                         fraud_rate=('ground_truth', 'mean')))
                """
            ),
            code(
                """
                # Two batches verify T4 memory and batched generation before the full job.
                SMOKE_OUTPUT = RUN_ROOT / 'base' / (
                    f'smoke_bs{INFERENCE_BATCH_SIZE}.parquet'
                )
                run_streaming(
                    [sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                     '--model', MODEL_ID, '--revision', MODEL_REVISION,
                     '--prompts', str(PROMPTS), '--split', 'validation',
                     '--output', str(SMOKE_OUTPUT), '--id-field', 'application_id',
                     '--batch-size', str(INFERENCE_BATCH_SIZE),
                     '--limit', str(INFERENCE_BATCH_SIZE * 2),
                     '--checkpoint-every', str(INFERENCE_CHECKPOINT_EVERY),
                     '--progress-every', str(INFERENCE_PROGRESS_EVERY),
                     '--max-prompt-length', '2048', '--max-new-tokens', '8',
                     '--load-in-4bit', '--bnb-4bit-use-double-quant',
                     '--language-model-only'],
                    cwd=PROJECT_ROOT,
                )
                smoke = pd.read_parquet(SMOKE_OUTPUT)
                assert len(smoke) == INFERENCE_BATCH_SIZE * 2
                assert smoke.inference_batch_size.eq(INFERENCE_BATCH_SIZE).all()
                print('Smoke p95 batch latency (s):', smoke.latency_s.quantile(0.95))
                """
            ),
            code(
                """
                BASE_OUTPUT = RUN_ROOT / 'base' / (
                    f'validation_bs{INFERENCE_BATCH_SIZE}.parquet'
                )
                LEGACY_OUTPUT = RUN_ROOT / 'base/validation.parquet'
                for label, output in {'legacy batch-1': LEGACY_OUTPUT,
                                      'current': BASE_OUTPUT}.items():
                    partial = output.with_suffix('.partial.jsonl')
                    saved_rows = 0
                    if partial.exists():
                        with partial.open(encoding='utf-8') as handle:
                            saved_rows = sum(1 for line in handle if line.strip())
                    print(f'{label} checkpoint: {saved_rows:,} rows at {partial}')

                run_streaming(
                    [sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                     '--model', MODEL_ID, '--revision', MODEL_REVISION,
                     '--prompts', str(PROMPTS), '--split', 'validation',
                     '--output', str(BASE_OUTPUT), '--id-field', 'application_id',
                     '--batch-size', str(INFERENCE_BATCH_SIZE),
                     '--checkpoint-every', str(INFERENCE_CHECKPOINT_EVERY),
                     '--progress-every', str(INFERENCE_PROGRESS_EVERY),
                     '--max-prompt-length', '2048', '--max-new-tokens', '8',
                     '--load-in-4bit', '--bnb-4bit-use-double-quant',
                     '--language-model-only'],
                    cwd=PROJECT_ROOT,
                )
                """
            ),
            code(
                """
                REPORT = RUN_ROOT / 'reports' / (
                    f'validation_base_bs{INFERENCE_BATCH_SIZE}.json'
                )
                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli', 'score-baf-reviewers',
                     '--data', str(CANONICAL), '--predictions', str(PREDICTIONS),
                     '--split', 'validation', '--system', f'base={BASE_OUTPUT}',
                     '--output', str(REPORT)],
                    cwd=PROJECT_ROOT, check=True,
                )
                base_report = json.loads(REPORT.read_text())['base']
                print(json.dumps(base_report, indent=2))
                assert base_report['reviewer']['parse_success_rate'] >= 0.995
                """
            ),
            markdown(
                """
                A failure of the ≤1% legitimate-application-decline gate is a measured base-model
                result, not a reason to alter the prompt after seeing validation. The prompt is now
                fixed; later prompt ablations belong to a separate experiment.

                **Next:** run `04_sft.ipynb` on L4 if available (T4 is supported but slower).
                """
            ),
        ],
        accelerator="T4",
    )


def build_white_box_diagnostic() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 03a — Semantic-profile gray-box diagnostic

                **Outcome:** a bounded 100-row diagnostic using real validation-review
                applications, train-only statistical context, structured evidence, relative
                risk-candidate probabilities, and input perturbations.

                This notebook does not overwrite the completed v1 Base result. Feedzai's BA/CA
                category values are anonymized, so the model receives their train-period frequency
                and fraud association rather than an invented literal meaning. SFT and GRPO remain
                paused until the diagnostic is manually approved.
                """
            ),
            bootstrap("[dev,llm]"),
            code(
                """
                import json
                import subprocess
                import sys

                import matplotlib.pyplot as plt
                import pandas as pd
                import torch
                from huggingface_hub import model_info
                from sklearn.metrics import average_precision_score, roc_auc_score

                assert torch.cuda.is_available(), 'Select a Colab GPU runtime.'
                print(torch.cuda.get_device_name(0))

                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'
                PREDICTIONS = BAF_ROOT / 'upstream/review_predictions.parquet'
                DIAGNOSTIC_ROOT = RUN_ROOT / 'diagnostics/semantic-profile-v1-compact-v2'
                DIAGNOSTIC_ROOT.mkdir(parents=True, exist_ok=True)
                PROFILE = DIAGNOSTIC_ROOT / 'train_oof_semantic_profile.json'
                DIAGNOSTIC_PROMPTS = DIAGNOSTIC_ROOT / 'validation_diagnostic_100.jsonl'
                DIAGNOSTIC_OUTPUT = DIAGNOSTIC_ROOT / 'base_diagnostic_100.parquet'
                PERTURBATIONS = DIAGNOSTIC_ROOT / 'base_diagnostic_perturbations.parquet'
                APPROVAL_MANIFEST = DIAGNOSTIC_ROOT / 'manual_approval.json'

                assert CANONICAL.exists(), 'Run BAF notebook 01 first.'
                assert PREDICTIONS.exists(), 'Run BAF notebook 02 first.'
                MODEL_ID = 'Qwen/Qwen3.5-4B'
                MODEL_REVISION = model_info(MODEL_ID).sha
                print('Pinned diagnostic model:', MODEL_ID, MODEL_REVISION)
                """
            ),
            markdown(
                """
                ## 1. Build train-only semantic context

                All rates and quantiles come from `train_oof` applications routed to review.
                Validation labels are used only later for sampling and after-the-fact comparison.
                """
            ),
            code(
                """
                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli',
                     'build-baf-semantic-profile', '--data', str(CANONICAL),
                     '--predictions', str(PREDICTIONS), '--output', str(PROFILE),
                     '--split', 'train_oof', '--prior-strength', '100',
                     '--quantile-bins', '10'],
                    cwd=PROJECT_ROOT, check=True,
                )
                profile = json.loads(PROFILE.read_text())
                print('Profile hash:', profile['profile_sha256'])
                print('Train-review rows:', profile['rows'])
                print('Train-review fraud rate:', f"{profile['base_fraud_rate']:.4%}")

                category_rows = []
                for field in ['housing_status', 'employment_status', 'payment_type']:
                    for value, context in profile['fields'][field]['values'].items():
                        category_rows.append({
                            'field': field, 'anonymous_value': value,
                            'count': context['count'], 'share': context['share'],
                            'smoothed_fraud_rate': context['smoothed_fraud_rate'],
                            'lift_vs_train_review_base': context['lift_vs_base'],
                        })
                display(pd.DataFrame(category_rows).sort_values(['field', 'count'],
                                                                 ascending=[True, False]))
                """
            ),
            markdown(
                """
                ## 2. Select 100 real applications

                The set contains 10 legitimate and 10 fraudulent applications in each of five
                upstream-score quantiles. It is a diagnostic set, not a natural-prevalence metric
                estimate. Ground truth is stored outside the model-visible messages.
                """
            ),
            code(
                """
                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli',
                     'build-baf-diagnostic-prompts', '--config', str(BAF_CONFIG_PATH),
                     '--data', str(CANONICAL), '--predictions', str(PREDICTIONS),
                     '--profile', str(PROFILE), '--output', str(DIAGNOSTIC_PROMPTS),
                     '--split', 'validation', '--score-quantiles', '5',
                     '--per-label-per-quantile', '10', '--sample-size', '100',
                     '--seed', '2026'],
                    cwd=PROJECT_ROOT, check=True,
                )
                diagnostic_records = [
                    json.loads(line) for line in DIAGNOSTIC_PROMPTS.read_text().splitlines()
                    if line
                ]
                diagnostic_frame = pd.DataFrame(diagnostic_records)
                display(diagnostic_frame.groupby(['score_quantile', 'ground_truth'])
                        .size().rename('rows').unstack())
                assert len(diagnostic_frame) == 100
                assert diagnostic_frame.approximate_tokens.max() <= 2048
                print('Diagnostic prompt version:', diagnostic_frame.prompt_version.unique())
                print('Conservative estimated token range:',
                      int(diagnostic_frame.approximate_tokens.min()), 'to',
                      int(diagnostic_frame.approximate_tokens.max()))
                sample = diagnostic_records[0]
                assert 'ground_truth' not in json.dumps(sample['decision_messages'])
                print(sample['decision_messages'][0]['content'])
                print(json.dumps(sample['payload'], indent=2)[:12000])
                """
            ),
            markdown(
                """
                ## 3. Run bounded diagnostic inference

                Before loading the 4B weights, the runner tokenizes all 200 decision/explanation
                prompts with the real Qwen tokenizer and refuses any prompt above 2,048 tokens.
                It then checkpoints every five applications, prints progress/GPU memory, and
                resumes only when model, revision, prompt hash, and row order still match. The
                compact-v2 directory is intentionally separate from the failed oversized v1 run.
                """
            ),
            code(
                """
                run_streaming(
                    [sys.executable, str(PROJECT_ROOT / 'scripts/diagnose_baf_qwen.py'),
                     '--model', MODEL_ID, '--revision', MODEL_REVISION,
                     '--prompts', str(DIAGNOSTIC_PROMPTS),
                     '--output', str(DIAGNOSTIC_OUTPUT),
                     '--perturbations-output', str(PERTURBATIONS),
                     '--max-input-tokens', '2048', '--explanation-tokens', '256',
                     '--checkpoint-every', '5', '--progress-every', '5',
                     '--load-in-4bit', '--bnb-4bit-use-double-quant'],
                    cwd=PROJECT_ROOT,
                )
                results = pd.read_parquet(DIAGNOSTIC_OUTPUT)
                perturbations = pd.read_parquet(PERTURBATIONS)
                assert len(results) == 100
                display(results.head())
                """
            ),
            markdown(
                """
                ## 4. Inspect decisions, explanations, and sensitivity

                Relative candidate probabilities compare only the five exact risk-level strings;
                they are not calibrated fraud probabilities. Explanation text is model-generated
                audit evidence, not hidden chain-of-thought.
                """
            ),
            code(
                """
                valid_decisions = results.decision_risk_level.notna()
                score = results.relative_expected_risk
                audit_summary = {
                    'decision_parse_success': float(valid_decisions.mean()),
                    'explanation_json_success': float(results.explanation_valid.mean()),
                    'decision_explanation_agreement': float(
                        results.decision_risk_level.eq(results.explanation_risk_level).mean()
                    ),
                    'invalid_field_citation_rows': int(
                        results.invalid_cited_fields.fillna('[]').ne('[]').sum()
                    ),
                    'anonymous_mapping_warning_rows': int(
                        results.anonymous_mapping_warning.fillna(False).sum()
                    ),
                    'diagnostic_roc_auc_balanced_sample': float(
                        roc_auc_score(results.ground_truth, score)
                    ),
                    'diagnostic_ap_balanced_sample': float(
                        average_precision_score(results.ground_truth, score)
                    ),
                }
                print(json.dumps(audit_summary, indent=2))
                display(pd.crosstab(results.ground_truth,
                                    results.decision_risk_level,
                                    margins=True))
                display(results.groupby('decision_risk_level').agg(
                    rows=('application_id', 'size'),
                    fraud_rate=('ground_truth', 'mean'),
                    mean_relative_p5=('relative_p_level_5', 'mean'),
                ))

                fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
                for label, group in results.groupby('ground_truth'):
                    axes[0].hist(group.relative_p_level_5, bins=15, alpha=0.55,
                                 label='fraud' if label else 'legitimate')
                axes[0].set_title('Relative Level-5 probability on diagnostic cases')
                axes[0].set_xlabel('Relative P(Level 5) among exact candidates')
                axes[0].set_ylabel('Applications')
                axes[0].legend()
                risk_counts = pd.crosstab(results.decision_risk_level,
                                          results.ground_truth)
                risk_counts.plot(kind='bar', ax=axes[1], color=['#2563EB', '#D97706'])
                axes[1].set_title('Generated risk level by ground truth')
                axes[1].set_xlabel('Risk level')
                axes[1].set_ylabel('Applications')
                axes[1].legend(['legitimate', 'fraud'])
                plt.tight_layout()
                plt.show()
                """
            ),
            code(
                """
                review_columns = [
                    'application_id', 'ground_truth', 'upstream_score',
                    'decision_risk_level', 'relative_p_level_5',
                    'relative_expected_risk', 'explanation_risk_level',
                    'invalid_cited_fields', 'anonymous_mapping_warning',
                    'decision_response', 'explanation_response',
                ]
                hard_cases = pd.concat([
                    results.loc[results.ground_truth.eq(0)].nlargest(
                        10, 'relative_p_level_5'),
                    results.loc[results.ground_truth.eq(1)].nsmallest(
                        10, 'relative_p_level_5'),
                ])
                display(hard_cases[review_columns])

                sensitivity = perturbations.groupby('perturbation').agg(
                    cases=('application_id', 'nunique'),
                    mean_delta_p5=('delta_p_level_5', 'mean'),
                    mean_abs_delta_p5=('delta_p_level_5', lambda values: values.abs().mean()),
                ).sort_values('mean_abs_delta_p5', ascending=False)
                display(sensitivity)
                """
            ),
            markdown(
                """
                ## 5. Manual gate

                Review the hard cases and raw explanations above. Approval freezes a separate v2
                evidence contract and permits full validation inference. It never overwrites v1.
                Leave the switch `False` until the outputs match the intended use of anonymous
                categories and the Level-5 policy.
                """
            ),
            code(
                """
                APPROVE_FULL_RUN = False

                if not APPROVE_FULL_RUN:
                    print('STOPPED BY DESIGN: diagnostic is complete; full v2 inference is disabled.')
                    print('Do not run notebooks 04 or 05 until this diagnostic is approved.')
                else:
                    approval = {
                        'approved': True,
                        'approved_prompt_version': 'baf-application-review-v2',
                        'profile_sha256': profile['profile_sha256'],
                        'diagnostic_prompt_sha256': json.loads(
                            DIAGNOSTIC_PROMPTS.with_suffix('.manifest.json').read_text()
                        )['prompt_sha256'],
                        'model_id': MODEL_ID,
                        'model_revision': MODEL_REVISION,
                        'repository_commit': GIT_COMMIT,
                    }
                    APPROVAL_MANIFEST.write_text(json.dumps(approval, indent=2))
                    V2_PROMPTS = DIAGNOSTIC_ROOT / 'validation_semantic_v2.jsonl'
                    V2_OUTPUT = DIAGNOSTIC_ROOT / (
                        f'validation_semantic_v2_bs{INFERENCE_BATCH_SIZE}.parquet'
                    )
                    V2_REPORT = DIAGNOSTIC_ROOT / 'validation_semantic_v2_report.json'
                    subprocess.run(
                        [sys.executable, '-m', 'fraud_detection.cli',
                         'build-baf-semantic-prompts', '--config', str(BAF_CONFIG_PATH),
                         '--data', str(CANONICAL), '--predictions', str(PREDICTIONS),
                         '--profile', str(PROFILE),
                         '--approval-manifest', str(APPROVAL_MANIFEST),
                         '--output', str(V2_PROMPTS),
                         '--split', 'validation'],
                        cwd=PROJECT_ROOT, check=True,
                    )
                    run_streaming(
                        [sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                         '--model', MODEL_ID, '--revision', MODEL_REVISION,
                         '--prompts', str(V2_PROMPTS), '--split', 'validation',
                         '--output', str(V2_OUTPUT), '--id-field', 'application_id',
                         '--batch-size', str(INFERENCE_BATCH_SIZE),
                         '--checkpoint-every', str(INFERENCE_CHECKPOINT_EVERY),
                         '--progress-every', str(INFERENCE_PROGRESS_EVERY),
                         '--max-prompt-length', '2048', '--max-new-tokens', '8',
                         '--load-in-4bit', '--bnb-4bit-use-double-quant',
                         '--language-model-only'],
                        cwd=PROJECT_ROOT,
                    )
                    subprocess.run(
                        [sys.executable, '-m', 'fraud_detection.cli',
                         'score-baf-reviewers', '--data', str(CANONICAL),
                         '--predictions', str(PREDICTIONS), '--split', 'validation',
                         '--system', f'semantic_v2={V2_OUTPUT}',
                         '--output', str(V2_REPORT)],
                        cwd=PROJECT_ROOT, check=True,
                    )
                    print(V2_REPORT.read_text())
                """
            ),
            markdown(
                """
                **Next:** do not start SFT or GRPO merely because this notebook executed. First
                inspect the explanations, candidate-probability separation, and perturbation table.
                Promotion of v2 creates a new experiment contract; v1 remains the negative Base
                benchmark.
                """
            ),
        ],
        accelerator="T4",
    )


def build_sft() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 04 — QLoRA supervised fine-tuning

                **Outcome:** an SFT LoRA adapter trained only on balanced `train_oof` review rows,
                followed by inference on the untouched natural-prevalence validation review cohort.

                L4 is preferred for time/cost; T4 is supported with 4-bit NF4, batch size 1, and
                gradient accumulation. Trainer checkpoints are stored on Drive and automatically
                resumed. Validation inference uses the same batched, resumable runner as Base.
                """
            ),
            bootstrap("[dev,llm]"),
            code(
                """
                import json
                import subprocess
                import sys
                import torch
                import pandas as pd
                from datasets import Dataset
                from peft import LoraConfig
                from transformers import AutoModelForCausalLM, AutoProcessor, BitsAndBytesConfig
                from transformers.trainer_utils import get_last_checkpoint
                from trl import SFTConfig, SFTTrainer

                assert torch.cuda.is_available(), 'Select a GPU runtime.'
                print(torch.cuda.get_device_name(0))
                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'
                PREDICTIONS = BAF_ROOT / 'upstream/review_predictions.parquet'
                TRAIN_PROMPTS = RUN_ROOT / 'prompts/train_oof_balanced_prompts.jsonl'
                VALIDATION_PROMPTS = RUN_ROOT / 'prompts/validation_review_prompts.jsonl'
                MODEL_MANIFEST = json.loads(
                    (RUN_ROOT / 'manifests/model_revision.json').read_text()
                )
                MODEL_ID = MODEL_MANIFEST['model_id']
                MODEL_REVISION = MODEL_MANIFEST['revision']
                assert MODEL_MANIFEST['inference_batch_size'] == INFERENCE_BATCH_SIZE
                SFT_DIR = RUN_ROOT / 'sft'
                SFT_CHECKPOINTS = SFT_DIR / 'checkpoints'
                ADAPTER = SFT_DIR / 'adapter'
                assert VALIDATION_PROMPTS.exists(), 'Run BAF notebook 03 first.'
                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli', 'build-baf-prompts',
                     '--config', str(BAF_CONFIG_PATH), '--data', str(CANONICAL),
                     '--predictions', str(PREDICTIONS), '--output', str(TRAIN_PROMPTS),
                     '--splits', 'train_oof', '--balance-ground-truth'],
                    cwd=PROJECT_ROOT, check=True,
                )
                """
            ),
            code(
                """
                train = pd.DataFrame([
                    json.loads(line) for line in TRAIN_PROMPTS.read_text().splitlines() if line
                ])
                validation = pd.DataFrame([
                    json.loads(line)
                    for line in VALIDATION_PROMPTS.read_text().splitlines() if line
                ])
                assert set(train.split) == {'train_oof'}
                assert train.ground_truth.value_counts().nunique() == 1
                evaluation_rows_per_class = min(
                    500, int(validation.ground_truth.value_counts().min())
                )
                validation = pd.concat([
                    group.sample(evaluation_rows_per_class, random_state=2026)
                    for _, group in validation.groupby('ground_truth')
                ], ignore_index=True).sample(frac=1, random_state=2026).reset_index(drop=True)

                def sft_record(row):
                    target = f"RISK_LEVEL: {5 if int(row.ground_truth) else 1}"
                    return {
                        'prompt': row.messages,
                        'completion': [{'role': 'assistant', 'content': target}],
                        'application_id': row.application_id,
                    }

                train_ds = Dataset.from_list([sft_record(r) for r in train.itertuples(index=False)])
                validation_ds = Dataset.from_list([
                    sft_record(r) for r in validation.itertuples(index=False)
                ])
                print(train_ds, validation_ds)
                display(train.ground_truth.value_counts())
                """
            ),
            code(
                """
                quantization = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
                tokenizer = processor.tokenizer
                tokenizer.padding_side = 'left'
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_ID, revision=MODEL_REVISION, quantization_config=quantization,
                    dtype=torch.float16, device_map='auto',
                )
                peft_config = LoraConfig(
                    r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                    task_type='CAUSAL_LM', target_modules='all-linear',
                    exclude_modules=r'.*(visual|vision).*',
                )
                training_args = SFTConfig(
                    output_dir=str(SFT_CHECKPOINTS), num_train_epochs=2,
                    learning_rate=2e-5, per_device_train_batch_size=1,
                    gradient_accumulation_steps=32, per_device_eval_batch_size=1,
                    eval_strategy='steps', eval_steps=50, save_strategy='steps',
                    save_steps=50, save_total_limit=2, logging_steps=10,
                    fp16=True, bf16=False, max_length=2048,
                    completion_only_loss=True, report_to='none', seed=2026,
                )
                trainer = SFTTrainer(
                    model=model, args=training_args, train_dataset=train_ds,
                    eval_dataset=validation_ds, processing_class=tokenizer,
                    peft_config=peft_config,
                )
                last_checkpoint = (
                    get_last_checkpoint(str(SFT_CHECKPOINTS))
                    if SFT_CHECKPOINTS.exists() else None
                )
                print('SFT resume checkpoint:', last_checkpoint or 'none; starting fresh')
                torch.cuda.reset_peak_memory_stats()
                trainer.train(resume_from_checkpoint=last_checkpoint)
                print('SFT peak GPU allocated GiB:',
                      torch.cuda.max_memory_allocated() / 1024**3)
                trainer.save_model(str(ADAPTER))
                processor.save_pretrained(str(ADAPTER))
                print('Saved adapter:', ADAPTER)
                """
            ),
            code(
                """
                # Release training objects before deterministic adapter inference.
                del trainer, model
                import gc
                gc.collect()
                torch.cuda.empty_cache()

                SFT_OUTPUT = SFT_DIR / f'validation_bs{INFERENCE_BATCH_SIZE}.parquet'
                run_streaming(
                    [sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                     '--model', MODEL_ID, '--revision', MODEL_REVISION,
                     '--adapter', str(ADAPTER), '--prompts', str(VALIDATION_PROMPTS),
                     '--split', 'validation', '--output', str(SFT_OUTPUT),
                     '--id-field', 'application_id',
                     '--batch-size', str(INFERENCE_BATCH_SIZE),
                     '--checkpoint-every', str(INFERENCE_CHECKPOINT_EVERY),
                     '--progress-every', str(INFERENCE_PROGRESS_EVERY),
                     '--max-prompt-length', '2048',
                     '--max-new-tokens', '8', '--load-in-4bit',
                     '--bnb-4bit-use-double-quant', '--language-model-only'],
                    cwd=PROJECT_ROOT,
                )
                """
            ),
            code(
                """
                BASE_OUTPUT = RUN_ROOT / 'base' / (
                    f'validation_bs{INFERENCE_BATCH_SIZE}.parquet'
                )
                REPORT = RUN_ROOT / 'reports' / (
                    f'validation_base_sft_bs{INFERENCE_BATCH_SIZE}.json'
                )
                subprocess.run(
                    [sys.executable, '-m', 'fraud_detection.cli', 'score-baf-reviewers',
                     '--data', str(CANONICAL), '--predictions', str(PREDICTIONS),
                     '--split', 'validation', '--system', f'base={BASE_OUTPUT}',
                     '--system', f'sft={SFT_OUTPUT}', '--output', str(REPORT)],
                    cwd=PROJECT_ROOT, check=True,
                )
                comparison = json.loads(REPORT.read_text())
                display(pd.DataFrame({name: value['combined_policy']
                                      for name, value in comparison.items()}).T)
                """
            ),
            markdown(
                """
                **Next:** run `05_grpo.ipynb`. SFT is not assumed to improve the policy; that is the
                measured hypothesis. Keep the adapter even when it loses because it is part of the
                declared comparison.
                """
            ),
        ],
        accelerator="L4",
    )


def build_grpo() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 05 — Outcome-reward GRPO

                **Outcome:** a GRPO QLoRA adapter initialized independently from the same frozen base
                model as SFT, optimized for exact risk-level output and asymmetric policy cost.
                Level 5 blocks; levels 1–4 allow.

                First run a bounded L4 smoke test. Run the full job on L4 unless it OOMs or measured
                throughput shows A100 has lower projected total cost. The independent initialization
                keeps Base→SFT and Base→GRPO comparisons interpretable and avoids stacking effects.
                """
            ),
            bootstrap("[dev,llm]"),
            code(
                """
                import json
                import subprocess
                import sys
                import torch
                import pandas as pd
                from datasets import Dataset
                from peft import LoraConfig
                from transformers import AutoProcessor, BitsAndBytesConfig
                from transformers.trainer_utils import get_last_checkpoint
                from trl import GRPOConfig, GRPOTrainer

                from fraud_detection.baf.rewards import baf_outcome_rewards

                assert torch.cuda.is_available(), 'Select an L4 or A100 runtime.'
                print(torch.cuda.get_device_name(0))
                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'
                PREDICTIONS = BAF_ROOT / 'upstream/review_predictions.parquet'
                TRAIN_PROMPTS = RUN_ROOT / 'prompts/train_oof_balanced_prompts.jsonl'
                VALIDATION_PROMPTS = RUN_ROOT / 'prompts/validation_review_prompts.jsonl'
                MODEL_MANIFEST = json.loads(
                    (RUN_ROOT / 'manifests/model_revision.json').read_text()
                )
                MODEL_ID = MODEL_MANIFEST['model_id']
                MODEL_REVISION = MODEL_MANIFEST['revision']
                assert MODEL_MANIFEST['inference_batch_size'] == INFERENCE_BATCH_SIZE
                GRPO_DIR = RUN_ROOT / 'grpo'
                ADAPTER = GRPO_DIR / 'adapter'
                assert VALIDATION_PROMPTS.exists(), 'Run BAF notebook 03 first.'
                if not TRAIN_PROMPTS.exists():
                    subprocess.run(
                        [sys.executable, '-m', 'fraud_detection.cli', 'build-baf-prompts',
                         '--config', str(BAF_CONFIG_PATH), '--data', str(CANONICAL),
                         '--predictions', str(PREDICTIONS), '--output', str(TRAIN_PROMPTS),
                         '--splits', 'train_oof', '--balance-ground-truth'],
                        cwd=PROJECT_ROOT, check=True,
                    )

                train = pd.DataFrame([
                    json.loads(line) for line in TRAIN_PROMPTS.read_text().splitlines() if line
                ])
                assert set(train.split) == {'train_oof'}
                assert train.ground_truth.value_counts().nunique() == 1
                train_ds = Dataset.from_list([
                    {'prompt': row.messages, 'ground_truth': int(row.ground_truth),
                     'application_id': row.application_id}
                    for row in train.itertuples(index=False)
                ])
                print(train_ds)
                display(train.ground_truth.value_counts())
                """
            ),
            code(
                """
                quantization = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                peft_config = LoraConfig(
                    r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                    task_type='CAUSAL_LM', target_modules='all-linear',
                    exclude_modules=r'.*(visual|vision).*',
                )
                processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
                tokenizer = processor.tokenizer
                tokenizer.padding_side = 'left'
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token = tokenizer.eos_token

                # First set MAX_STEPS=2. After the smoke test succeeds, set it to -1 and rerun
                # this cell plus the training cell for the declared one-epoch experiment.
                MAX_STEPS = 2
                GRPO_CHECKPOINTS = GRPO_DIR / (
                    'smoke_checkpoints' if MAX_STEPS != -1 else 'checkpoints'
                )
                args = GRPOConfig(
                    output_dir=str(GRPO_CHECKPOINTS), learning_rate=1e-6,
                    num_train_epochs=1, max_steps=MAX_STEPS,
                    per_device_train_batch_size=1, gradient_accumulation_steps=16,
                    num_generations=4, max_prompt_length=2048, max_completion_length=8,
                    fp16=True, bf16=False, gradient_checkpointing=True,
                    logging_steps=1, save_steps=25, save_total_limit=2,
                    report_to='none', seed=2026, remove_unused_columns=False,
                    model_init_kwargs={'revision': MODEL_REVISION, 'dtype': torch.float16},
                )
                trainer = GRPOTrainer(
                    model=MODEL_ID, reward_funcs=baf_outcome_rewards, args=args,
                    train_dataset=train_ds, processing_class=tokenizer,
                    quantization_config=quantization, peft_config=peft_config,
                )
                print('MAX_STEPS:', MAX_STEPS)
                """
            ),
            markdown(
                """
                The smoke run is diagnostic only. A publishable adapter requires `MAX_STEPS=-1` and
                the complete balanced train-OOF dataset. L4 is tried first; move the identical run to
                A100 only after an L4 OOM or a measured lower projected total cost.
                """
            ),
            code(
                """
                last_checkpoint = None
                if MAX_STEPS == -1 and GRPO_CHECKPOINTS.exists():
                    last_checkpoint = get_last_checkpoint(str(GRPO_CHECKPOINTS))
                print('GRPO resume checkpoint:', last_checkpoint or 'none; starting fresh')
                torch.cuda.reset_peak_memory_stats()
                trainer.train(resume_from_checkpoint=last_checkpoint)
                print('GRPO peak GPU allocated GiB:',
                      torch.cuda.max_memory_allocated() / 1024**3)
                if MAX_STEPS != -1:
                    print('Smoke run finished; no publishable adapter was written.')
                else:
                    trainer.save_model(str(ADAPTER))
                    processor.save_pretrained(str(ADAPTER))
                    print('Saved full-run adapter:', ADAPTER)
                """
            ),
            code(
                """
                if MAX_STEPS == -1:
                    import gc
                    del trainer
                    gc.collect()
                    torch.cuda.empty_cache()

                    GRPO_OUTPUT = (
                        GRPO_DIR / f'validation_bs{INFERENCE_BATCH_SIZE}.parquet'
                    )
                    run_streaming(
                        [sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                         '--model', MODEL_ID, '--revision', MODEL_REVISION,
                         '--adapter', str(ADAPTER), '--prompts', str(VALIDATION_PROMPTS),
                         '--split', 'validation', '--output', str(GRPO_OUTPUT),
                         '--id-field', 'application_id',
                         '--batch-size', str(INFERENCE_BATCH_SIZE),
                         '--checkpoint-every', str(INFERENCE_CHECKPOINT_EVERY),
                         '--progress-every', str(INFERENCE_PROGRESS_EVERY),
                         '--max-prompt-length', '2048',
                         '--max-new-tokens', '8', '--load-in-4bit',
                         '--bnb-4bit-use-double-quant', '--language-model-only'],
                        cwd=PROJECT_ROOT,
                    )
                else:
                    print('Set MAX_STEPS=-1 and complete training before validation inference.')
                """
            ),
            markdown(
                """
                **Next:** run `06_frozen_evaluation.ipynb`. Do not render month-7 test prompts until
                Base, SFT, GRPO checkpoints, block threshold, and metrics are frozen.
                """
            ),
        ],
        accelerator="L4",
    )


def build_evaluation() -> dict[str, Any]:
    return notebook(
        [
            markdown(
                """
                # BAF 06 — Frozen Base/SFT/GRPO comparison

                **Outcome:** one validation scorecard and, only after freezing all choices, one
                sealed month-7 test scorecard. Use the same GPU class and identical 4-bit inference
                settings for all three systems; T4 is the cost-default.
                """
            ),
            bootstrap("[dev,llm]"),
            code(
                """
                import json
                import subprocess
                import sys
                import pandas as pd

                CANONICAL = BAF_ROOT / 'data/canonical/baf-base-v1.parquet'
                PREDICTIONS = BAF_ROOT / 'upstream/review_predictions.parquet'
                outputs = {
                    'base': RUN_ROOT / 'base' / f'validation_bs{INFERENCE_BATCH_SIZE}.parquet',
                    'sft': RUN_ROOT / 'sft' / f'validation_bs{INFERENCE_BATCH_SIZE}.parquet',
                    'grpo': RUN_ROOT / 'grpo' / f'validation_bs{INFERENCE_BATCH_SIZE}.parquet',
                }
                for name, path in outputs.items():
                    assert path.exists(), f'Missing {name}: {path}'

                validation_predictions = pd.read_parquet(PREDICTIONS)
                expected_review_ids = set(validation_predictions.loc[
                    validation_predictions.split.eq('validation')
                    & validation_predictions.route_action.eq('review'),
                    'application_id',
                ].astype(str))
                artifact_audit = []
                prompt_hashes = set()
                for name, path in outputs.items():
                    frame = pd.read_parquet(path)
                    observed_ids = set(frame.application_id.astype(str))
                    assert observed_ids == expected_review_ids, (
                        f'{name} is incomplete or belongs to another review cohort'
                    )
                    assert frame.inference_batch_size.eq(INFERENCE_BATCH_SIZE).all()
                    assert frame.prompt_sha256.nunique() == 1
                    prompt_hashes.add(frame.prompt_sha256.iloc[0])
                    artifact_audit.append({
                        'system': name,
                        'rows': len(frame),
                        'batch_size': int(frame.inference_batch_size.iloc[0]),
                        'prompt_sha256': frame.prompt_sha256.iloc[0],
                    })
                assert len(prompt_hashes) == 1
                display(pd.DataFrame(artifact_audit))

                REPORT = RUN_ROOT / 'reports' / (
                    f'validation_final_bs{INFERENCE_BATCH_SIZE}.json'
                )
                command = [sys.executable, '-m', 'fraud_detection.cli',
                           'score-baf-reviewers', '--data', str(CANONICAL),
                           '--predictions', str(PREDICTIONS), '--split', 'validation']
                for name, path in outputs.items():
                    command += ['--system', f'{name}={path}']
                command += ['--output', str(REPORT)]
                subprocess.run(command, cwd=PROJECT_ROOT, check=True)
                report = json.loads(REPORT.read_text())
                rows = {
                    'upstream_only': {
                        **next(iter(report.values()))['upstream_only'],
                        'review_rate': 0.0,
                        'parse_success_rate': None,
                        'reviewer_roc_auc': None,
                        'reviewer_average_precision': None,
                        'mean_prompt_tokens': None,
                        'p95_latency_s': None,
                    },
                    **{
                        name: {
                            **value['combined_policy'],
                            'review_rate': value['review_rate'],
                            'parse_success_rate': value['reviewer']['parse_success_rate'],
                            'reviewer_roc_auc': value['reviewer']['roc_auc'],
                            'reviewer_average_precision': value['reviewer']['average_precision'],
                            'mean_prompt_tokens': value['reviewer']['mean_prompt_tokens'],
                            'p95_latency_s': value['reviewer']['p95_latency_s'],
                        }
                        for name, value in report.items()
                    },
                }
                scorecard = pd.DataFrame(rows).T
                display(scorecard)
                scorecard.to_csv(
                    RUN_ROOT / 'reports' / f'validation_final_bs{INFERENCE_BATCH_SIZE}.csv'
                )
                """
            ),
            code(
                """
                gates = pd.DataFrame({
                    'parse_gate': scorecard.parse_success_rate >= 0.995,
                    'decline_gate': scorecard.legitimate_application_decline_rate <= 0.01,
                })
                gates['passes'] = gates.all(axis=1)
                display(gates)
                print('Highest recall among passing systems:')
                display(scorecard.loc[gates.passes].sort_values('recall', ascending=False).head(1))
                """
            ),
            markdown(
                """
                ## One-time test opening

                Before proceeding, save the selected checkpoint/adapter hash, repository commit,
                model revision, prompt/template hashes, router policy, block threshold, and metric
                definitions. Then render only test prompts, run each frozen system once, and invoke
                `score-baf-reviewers --split test`. Do not tune after seeing month 7.

                The main claim is bounded: adding a fixed Qwen reviewer to low-confidence LightGBM
                account-opening decisions, and measuring the incremental effect of SFT and GRPO.
                It is not a Coinbase reproduction claim.
                """
            ),
            code(
                """
                # Keep this False until validation choices and artifact hashes are frozen.
                OPEN_SEALED_TEST = False

                if not OPEN_SEALED_TEST:
                    print('Month 7 remains sealed. Set OPEN_SEALED_TEST=True exactly once after freeze.')
                else:
                    TEST_PROMPTS = RUN_ROOT / 'prompts/test_review_prompts.jsonl'
                    subprocess.run(
                        [sys.executable, '-m', 'fraud_detection.cli', 'build-baf-prompts',
                         '--config', str(BAF_CONFIG_PATH), '--data', str(CANONICAL),
                         '--predictions', str(PREDICTIONS), '--output', str(TEST_PROMPTS),
                         '--splits', 'test'],
                        cwd=PROJECT_ROOT, check=True,
                    )
                    model_manifest = json.loads(
                        (RUN_ROOT / 'manifests/model_revision.json').read_text()
                    )
                    model_id = model_manifest['model_id']
                    model_revision = model_manifest['revision']
                    assert model_manifest['inference_batch_size'] == INFERENCE_BATCH_SIZE
                    test_outputs = {
                        'base': (RUN_ROOT / 'base' /
                                 f'test_bs{INFERENCE_BATCH_SIZE}.parquet', None),
                        'sft': (RUN_ROOT / 'sft' /
                                f'test_bs{INFERENCE_BATCH_SIZE}.parquet',
                                RUN_ROOT / 'sft/adapter'),
                        'grpo': (RUN_ROOT / 'grpo' /
                                 f'test_bs{INFERENCE_BATCH_SIZE}.parquet',
                                 RUN_ROOT / 'grpo/adapter'),
                    }
                    for name, (output, adapter) in test_outputs.items():
                        command = [
                            sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
                            '--model', model_id, '--revision', model_revision,
                            '--prompts', str(TEST_PROMPTS), '--split', 'test',
                            '--output', str(output), '--id-field', 'application_id',
                            '--batch-size', str(INFERENCE_BATCH_SIZE),
                            '--checkpoint-every', str(INFERENCE_CHECKPOINT_EVERY),
                            '--progress-every', str(INFERENCE_PROGRESS_EVERY),
                            '--max-prompt-length', '2048', '--max-new-tokens', '8',
                            '--load-in-4bit', '--bnb-4bit-use-double-quant',
                            '--language-model-only',
                        ]
                        if adapter is not None:
                            assert adapter.exists(), f'Missing {name} adapter: {adapter}'
                            command += ['--adapter', str(adapter)]
                        run_streaming(command, cwd=PROJECT_ROOT)

                    TEST_REPORT = RUN_ROOT / 'reports' / (
                        f'test_final_bs{INFERENCE_BATCH_SIZE}.json'
                    )
                    command = [
                        sys.executable, '-m', 'fraud_detection.cli',
                        'score-baf-reviewers', '--data', str(CANONICAL),
                        '--predictions', str(PREDICTIONS), '--split', 'test',
                    ]
                    for name, (output, _) in test_outputs.items():
                        command += ['--system', f'{name}={output}']
                    command += ['--output', str(TEST_REPORT)]
                    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
                    print('Saved sealed test report:', TEST_REPORT)
                """
            ),
        ],
        accelerator="T4",
    )


def main() -> None:
    write_notebook("01_prepare_baf.ipynb", build_prepare())
    write_notebook("02_upstream_and_router.ipynb", build_upstream())
    write_notebook("03_fixed_prompt_and_base.ipynb", build_base())
    write_notebook("03a_white_box_diagnostic.ipynb", build_white_box_diagnostic())
    write_notebook("04_sft.ipynb", build_sft())
    write_notebook("05_grpo.ipynb", build_grpo())
    write_notebook("06_frozen_evaluation.ipynb", build_evaluation())


if __name__ == "__main__":
    main()
