"""Build and normalize the Agent-first Colab learning path.

This script keeps notebook numbers, links, and hand-off artifacts consistent after
moving data preparation and traditional-model training into ``notebooks/optional``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from colab_bootstrap import normalize_all
from harden_dataset_notebooks import harden_dataset_notebooks

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source: str, *, tag: str | None = None):
    cell = nbf.v4.new_markdown_cell(source.strip())
    if tag:
        cell.metadata["tags"] = [tag]
    return cell


def code(source: str, *, tag: str | None = None):
    cell = nbf.v4.new_code_cell(source.strip())
    if tag:
        cell.metadata["tags"] = [tag]
    return cell


def write_notebook(path: Path, cells: list) -> None:
    notebook = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"name": path.name, "provenance": []},
        },
    )
    nbf.write(notebook, path)


def build_upstream_bundle_notebook() -> None:
    path = NOTEBOOKS / "01_load_upstream_bundle.ipynb"
    cells = [
        markdown(
            """
# 01 — Load and verify the frozen upstream fraud stack

**Outcome:** install one immutable traditional-model bundle into Google Drive and
verify every file before any Agent, prompt, or Qwen experiment begins.

This is the default learning path. It treats the existing rules/model/router as a
production dependency instead of retraining it. To learn how that dependency was
built, use the two notebooks under `notebooks/optional/`.
"""
        ),
        markdown(
            """
## References, input, and expected result

**Project contract:** [upstream bundle specification](../configs/upstream/ieee_cis_v1.yaml),
[bundle implementation](../src/fraud_detection/upstream/bundle.py), and
[Coinbase reproduction boundary](../docs/coinbase-reproduction-contract.md).

**Method references:** [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook)
for the public traditional baseline and [MLRun fraud demo](https://github.com/mlrun/demo-fraud)
for a production-shaped feature/serving reference. Neither is Coinbase's private model.

**Input:** a private directory named `ieee-cis-upstream-v1` copied to the project
folder on Google Drive. Until a checksum-pinned release asset is published, create
it once with [OPTIONAL 01](optional/01_prepare_main_dataset.ipynb) and
[OPTIONAL 02](optional/02_traditional_fraud.ipynb). The project deliberately does
not invent a download URL.

**Expected result:** canonical transactions, review predictions, split policy,
router policy, metrics, and manifests installed at stable Drive paths. No model is
fit and no threshold is tuned in this notebook.
"""
        ),
        markdown(
            """
## 0. Setup

This notebook bootstraps a fresh Colab session independently and needs CPU only.
It fails closed if the bundle is missing, modified, incomplete, or conflicts with
different existing artifacts.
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

import pandas as pd
import yaml

PROJECT_ROOT = Path('/content/agent-augmented-fraud-detection')
DRIVE_ROOT = Path('/content/drive/MyDrive/fraud-detection-reproduction')
CONFIG = PROJECT_ROOT / 'configs/upstream/ieee_cis_v1.yaml'
BUNDLE_DIR = DRIVE_ROOT / 'upstream/ieee-cis-upstream-v1'

assert (PROJECT_ROOT / 'pyproject.toml').exists(), 'Repository bootstrap failed.'
subprocess.run([sys.executable, '-m', 'pip', 'install', str(PROJECT_ROOT)], check=True)

bundle_config = yaml.safe_load(CONFIG.read_text())
display(pd.DataFrame([
    {'bundle_id': bundle_config['bundle_id'],
     'status': bundle_config['status'],
     'release_url': bundle_config['distribution']['release_url'] or 'NOT PUBLISHED'}
]))
"""
        ),
        markdown(
            """
## 1. Locate the immutable bundle

The main track begins from a frozen artifact, not a moving Git branch or an
unversioned model file. The bundle directory must contain
`upstream_bundle_manifest.json`; that manifest records the SHA-256 digest and
relative path of every required file.
"""
        ),
        code(
            """
MANIFEST = BUNDLE_DIR / 'upstream_bundle_manifest.json'
if not MANIFEST.exists():
    raise FileNotFoundError(
        f'Frozen upstream bundle not found at {BUNDLE_DIR}. '
        'Copy the published bundle there when available, or run OPTIONAL 01 and OPTIONAL 02 once.'
    )

bundle_manifest = json.loads(MANIFEST.read_text())
display(pd.DataFrame(bundle_manifest['files']).T[['relative_path', 'bytes', 'sha256']])
print('Bundle:', bundle_manifest['bundle_id'])
"""
        ),
        markdown(
            """
## 2. Verify first, then install

Verification recomputes every hash and validates the prediction contract:
transaction IDs are unique, actions are only `allow/review/block`, and the
`train_oof`, `validation`, and `test` splits exist. Installation copies verified
files into the stable paths expected by every later notebook. Existing identical
files are reused; different files are never overwritten silently.
"""
        ),
        code(
            """
verify = subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'verify-upstream-bundle',
    '--bundle-dir', str(BUNDLE_DIR),
], check=True, capture_output=True, text=True)
verification = json.loads(verify.stdout)
assert verification['verified'] is True
display(pd.DataFrame([verification]))

install = subprocess.run([
    sys.executable, '-m', 'fraud_detection.cli', 'install-upstream-bundle',
    '--bundle-dir', str(BUNDLE_DIR), '--workspace-root', str(DRIVE_ROOT),
], check=True, capture_output=True, text=True)
installation = json.loads(install.stdout)
display(pd.DataFrame([installation]))
"""
        ),
        markdown(
            """
## 3. Inspect the hand-off contract

The Agent track may inspect the frozen routing behavior but must not retrain the
traditional model or change its thresholds after prompt/model comparison begins.
Only `train_oof` and validation outcomes are summarized here; final test outcomes
remain closed until notebook 07.
"""
        ),
        code(
            """
CANONICAL = DRIVE_ROOT / bundle_config['required_files']['canonical_dataset']
PREDICTIONS = DRIVE_ROOT / bundle_config['required_files']['review_predictions']

transactions = pd.read_parquet(CANONICAL)
predictions = pd.read_parquet(PREDICTIONS)
assert predictions['transaction_id'].astype(str).is_unique
assert set(predictions['route_action']) <= {'allow', 'review', 'block'}
assert {'train_oof', 'validation', 'test'} <= set(predictions['split'])

safe = predictions.loc[predictions['split'].isin(['train_oof', 'validation'])]
display(pd.crosstab(safe['split'], safe['route_action'], margins=True))
display(pd.DataFrame([{
    'canonical_rows': len(transactions),
    'prediction_rows': len(predictions),
    'start': transactions['event_time'].min(),
    'end': transactions['event_time'].max(),
    'bundle_manifest_sha256': verification['manifest_sha256'],
}]))
"""
        ),
        markdown(
            """
## Gate and next step

Continue to [notebook 02](02_review_routing_and_context.ipynb) only when:

1. verification reports `verified: true`;
2. all seven required artifacts are installed or safely reused;
3. the prediction IDs are unique and all three route actions/splits satisfy the contract; and
4. the bundle manifest hash is recorded with the experiment.

If you change the upstream model, data split, feature code, or router policy, create
a new bundle ID. Do not replace files inside this version.
"""
        ),
    ]
    write_notebook(path, cells)


def update_setup_and_routing() -> None:
    setup_path = NOTEBOOKS / "00_colab_setup.ipynb"
    setup = nbf.read(setup_path, as_version=4)
    setup.cells[-1].source = setup.cells[-1].source.replace(
        "Notebook 01 needs no GPU.",
        "Notebook 01 loads and verifies the frozen upstream bundle and needs no GPU.",
    )
    setup.metadata.setdefault("colab", {})["name"] = setup_path.name
    nbf.write(setup, setup_path)

    path = NOTEBOOKS / "02_review_routing_and_context.ipynb"
    notebook = nbf.read(path, as_version=4)
    notebook.cells[0].source = notebook.cells[0].source.replace(
        "# 03 — Review routing and prompt construction",
        "# 02 — Review routing and structured context",
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "notebook 02's canonical transaction Parquet and `review_predictions.parquet`",
        "notebook 01's verified canonical transaction Parquet and `review_predictions.parquet`",
    )
    notebook.cells[1].source = notebook.cells[1].source.replace(
        "**Expected artifact:** `data/processed/review_prompts.jsonl`, containing only reviewed `train_oof` and validation rows.",
        "**Expected artifact:** an initial `data/processed/review_prompts.jsonl` containing only reviewed `train_oof` and validation rows. Notebook 03 will render controlled prompt variants and freeze the selected version.",
    )
    notebook.cells[2].source = notebook.cells[2].source.replace(
        "'Complete notebook 02 first.'",
        "'Run notebook 01 and install the verified upstream bundle first.'",
    )
    notebook.cells[3].source = notebook.cells[3].source.replace(
        "Train the upstream model and Qwen separately; compose them only after both are frozen.",
        "The upstream model/router is already frozen by notebook 01. Qwen is trained separately and composed only through this contract.",
    )
    notebook.cells[-1].source += (
        "\n\n**Next:** run [notebook 03](03_prompt_engineering.ipynb) to compare the "
        "transaction-only, history/guidance, and full structured-context prompts before changing model weights."
    )
    notebook.metadata.setdefault("colab", {})["name"] = path.name
    nbf.write(notebook, path)


def update_optional_notebooks() -> None:
    for name in ["01_prepare_main_dataset.ipynb", "02_traditional_fraud.ipynb"]:
        path = NOTEBOOKS / "optional" / name
        notebook = nbf.read(path, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type != "markdown":
                continue
            cell.source = cell.source.replace("](../docs/", "](../../docs/")
            cell.source = cell.source.replace("](../src/", "](../../src/")
            cell.source = cell.source.replace("](../configs/", "](../../configs/")
            cell.source = cell.source.replace("](../references/", "](../../references/")
            cell.source = cell.source.replace("](../COLAB.md", "](../../COLAB.md")
        notebook.metadata.setdefault("colab", {})["name"] = name
        nbf.write(notebook, path)

    data_path = NOTEBOOKS / "optional" / "01_prepare_main_dataset.ipynb"
    data = nbf.read(data_path, as_version=4)
    data.cells[0].source = data.cells[0].source.replace(
        "# 01 — Prepare", "# OPTIONAL 01 — Prepare"
    )
    data.cells[0].source += (
        "\n\nThis notebook is not required on the default Agent track. Run it only to "
        "rebuild or study the frozen upstream dependency."
    )
    for cell in data.cells:
        if cell.cell_type == "markdown":
            cell.source = cell.source.replace(
                "This is the only data-ingestion path used by the canonical learning track. "
                "PaySim, IEEE-CIS, and BAF are optional later robustness studies; they are "
                "not interchangeable inputs to notebooks 02–06.",
                "This is the only data-ingestion path used to build the frozen canonical "
                "upstream bundle. PaySim, IEEE-CIS, and BAF are separate robustness studies; "
                "they are not interchangeable inputs to the Agent track.",
            )
    data.cells[-1].source = data.cells[-1].source.replace(
        "Continue to notebook 02", "Continue to OPTIONAL 02"
    ).replace(
        "Notebook 02 consumes", "OPTIONAL 02 consumes"
    )
    nbf.write(data, data_path)

    model_path = NOTEBOOKS / "optional" / "02_traditional_fraud.ipynb"
    model = nbf.read(model_path, as_version=4)
    model.cells[0].source = model.cells[0].source.replace(
        "# 02 — Traditional", "# OPTIONAL 02 — Traditional"
    ).replace("consume notebook 01", "consume OPTIONAL 01")
    model.cells[1].source = model.cells[1].source.replace(
        "notebook 01", "OPTIONAL 01"
    )
    model.cells[2].source = model.cells[2].source.replace(
        "'Complete notebook 01 first.'", "'Complete OPTIONAL 01 first.'"
    )
    model.cells[3].source = model.cells[3].source.replace("Notebook 01", "OPTIONAL 01")
    model.cells[7].source = model.cells[7].source.replace(
        "## 3. Train the upstream model", "## 3. Train and freeze the upstream model"
    )

    bundle_tag = "agent-track-freeze-bundle"
    model.cells = [
        cell
        for cell in model.cells
        if bundle_tag not in cell.metadata.get("tags", [])
    ]
    insert_at = len(model.cells) - 1
    model.cells[insert_at:insert_at] = [
        markdown(
            """
## 4. Freeze the hand-off bundle for the Agent track

This step packages the canonical dataset and the frozen model/router outputs into
the exact artifact consumed by mainline notebook 01. It verifies the routing
contract and records a SHA-256 digest for every file. Re-running the Agent track
does not retrain this model.
""",
            tag=bundle_tag,
        ),
        code(
            """
BUNDLE_CONFIG = PROJECT_ROOT / 'configs/upstream/ieee_cis_v1.yaml'
BUNDLE_DIR = DRIVE_ROOT / 'upstream/ieee-cis-upstream-v1'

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
print('Agent-track input:', BUNDLE_DIR)
""",
            tag=bundle_tag,
        ),
    ]
    model.cells[-1].source += (
        "\n\nThe default course now returns to "
        "[mainline notebook 01](../01_load_upstream_bundle.ipynb), which verifies and "
        "installs this immutable hand-off before Agent experiments begin."
    )
    nbf.write(model, model_path)


def update_sft_dpo_notebook() -> None:
    path = NOTEBOOKS / "05_sft_dpo.ipynb"
    notebook = nbf.read(path, as_version=4)
    notebook.cells = [
        cell for cell in notebook.cells if "agent-track-dpo" not in cell.metadata.get("tags", [])
    ]
    notebook.cells[0].source = """# 05 — Qwen baseline, LoRA SFT, and DPO ablations

**Outcome:** establish the required frozen Qwen3.5-9B base result, then optionally
compare two independent 9B parameter-efficient post-training methods: supervised
fine-tuning (SFT) and offline Direct Preference Optimization (DPO). Neither ablation
replaces the canonical RLVR/GRPO experiment in notebook 06."""
    notebook.cells[1].source = """## References, inputs, and expected result

**Model/training references:** [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B),
[TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer),
[TRL DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer),
[Coinbase Part 2](https://www.coinbase.com/blog/part-two-owning-intelligence-series),
the project [evaluation protocol](../docs/evaluation-protocol.md), and
[benchmark protocol](../docs/benchmark-protocol.md).

**Project configurations:** [SFT ablation](../configs/training/qwen3_5_9b_sft_ablation.yaml)
and [DPO ablation](../configs/training/qwen3_5_9b_dpo_ablation.yaml).

**Input:** notebook 03's validation-selected `review_prompts.jsonl` and notebook
04's verified benchmark. Training uses `train_oof`; model selection uses the
natural-prevalence validation split; test remains closed.

**Expected artifacts:** a complete base validation output plus optional, separate
SFT and DPO LoRA adapters and validation outputs. A partial `EVAL_LIMIT` run is
debug-only. Promotion is based on the full-population benchmark and all guardrails,
not training loss."""
    notebook.cells[3].source = notebook.cells[3].source.replace(
        "notebook 03B's", "notebook 03's"
    ).replace("Run notebook 03B", "Run notebook 03").replace(
        "Notebook 03B", "Notebook 03"
    )
    notebook.cells[8].source = notebook.cells[8].source.replace(
        "## 3. Train a LoRA adapter", "## 3. Optional SFT: train an independent LoRA adapter"
    )
    notebook.cells[10].source = """## 4. Evaluate the SFT adapter with the identical reviewer

Use the same prompt, deterministic decoding, parser, subset, and risk threshold as
the base run. For selection, compare natural-prevalence validation metrics plus
parse rate and latency—not training loss alone."""
    notebook.cells[11].source = """if RUN_SFT_ABLATION:
    model = trainer.model.eval()
    sft_outputs = score_frame(
        val_frame, EVAL_LIMIT, output_model=str(SFT_DIR / 'adapter'),
        output_revision='local-adapter',
    )
    sft_outputs.to_parquet(SFT_DIR / 'validation_sft.parquet', index=False)
    print(json.dumps(evaluate_review_outputs(sft_outputs), indent=2))
else:
    print('No SFT output; the frozen selected-prompt base remains the comparator.')"""

    insert_at = next(
        i for i, cell in enumerate(notebook.cells) if "Optionally merge the SFT ablation" in cell.source
    )
    dpo_cells = [
        markdown(
            """
## 5. Build the offline DPO preference pairs

DPO is a separate optimization method, not online reinforcement learning. Each
training row needs the same prompt plus a preferred (`chosen`) and dispreferred
(`rejected`) completion. This project creates a deterministic binary pair from the
matured outcome. That is useful as a controlled ablation, but it is weaker than
collecting multiple realistic model responses and ranking them with a richer
outcome-aware rule. It is not Coinbase's published RLVR recipe.
""",
            tag="agent-track-dpo",
        ),
        code(
            """
def as_dpo_record(row):
    fraud = bool(int(row.ground_truth))
    chosen = f"RISK_LEVEL: {5 if fraud else 1}"
    rejected = f"RISK_LEVEL: {1 if fraud else 5}"
    return {
        'prompt': row.messages,
        'chosen': [{'role': 'assistant', 'content': chosen}],
        'rejected': [{'role': 'assistant', 'content': rejected}],
        'transaction_id': row.transaction_id,
    }

dpo_train_ds = Dataset.from_list([
    as_dpo_record(row) for row in train_frame.itertuples(index=False)
])
dpo_val_ds = Dataset.from_list([
    as_dpo_record(row) for row in val_frame.itertuples(index=False)
])
assert {'prompt', 'chosen', 'rejected'} <= set(dpo_train_ds.column_names)
display(pd.DataFrame(dpo_train_ds.select(range(min(3, len(dpo_train_ds)))).to_list()))
""",
            tag="agent-track-dpo",
        ),
        markdown(
            """
## 6. Optional DPO: train a fresh LoRA adapter

DPO must start from the same pinned base checkpoint as the SFT and GRPO comparisons;
it must not continue from the SFT adapter. Run DPO in a fresh GPU runtime when SFT
was already run. TRL uses the frozen base behavior as the reference policy and
optimizes the relative likelihood of the chosen completion over the rejected one.
""",
            tag="agent-track-dpo",
        ),
        code(
            """
RUN_DPO_ABLATION = False
DPO_DIR = DRIVE_ROOT / 'artifacts/qwen-dpo-ablation'
DPO_DIR.mkdir(parents=True, exist_ok=True)

if RUN_DPO_ABLATION:
    if RUN_SFT_ABLATION:
        raise RuntimeError('Run DPO in a fresh runtime so it starts from the pinned base, not SFT.')

    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    del model
    torch.cuda.empty_cache()

    dpo_peft = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
        task_type='CAUSAL_LM', target_modules='all-linear',
        exclude_modules=r'.*(visual|vision).*',
    )
    dpo_args = DPOConfig(
        output_dir=str(DPO_DIR / 'checkpoints'),
        num_train_epochs=1, learning_rate=1e-5, beta=0.1,
        loss_type='sigmoid', max_length=MAX_LENGTH,
        per_device_train_batch_size=1, gradient_accumulation_steps=64,
        per_device_eval_batch_size=1, eval_strategy='steps', eval_steps=25,
        save_strategy='steps', save_steps=25, save_total_limit=2,
        logging_steps=5, bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(), report_to='none', seed=2026,
    )
    dpo_model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=dtype, device_map='auto'
    )
    dpo_processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    dpo_trainer = DPOTrainer(
        model=dpo_model, ref_model=None, args=dpo_args,
        train_dataset=dpo_train_ds, eval_dataset=dpo_val_ds,
        processing_class=dpo_processor, peft_config=dpo_peft,
    )
    dpo_trainer.train()
    dpo_trainer.save_model(str(DPO_DIR / 'adapter'))
    dpo_processor.save_pretrained(str(DPO_DIR / 'adapter'))

    model = dpo_trainer.model.eval()
    processor = dpo_processor
    dpo_outputs = score_frame(
        val_frame, EVAL_LIMIT, output_model=str(DPO_DIR / 'adapter'),
        output_revision='local-adapter',
    )
    dpo_outputs.to_parquet(DPO_DIR / 'validation_dpo.parquet', index=False)
    print(json.dumps(evaluate_review_outputs(dpo_outputs), indent=2))
else:
    print('DPO skipped. Enable only as a declared independent ablation.')
""",
            tag="agent-track-dpo",
        ),
        markdown(
            """
## 7. Compare every completed system on the frozen validation benchmark

The scorer recombines each reviewer with exactly the same upstream allow/block
decisions. This is the decision point: prompt-only, SFT, DPO, and later GRPO must
all beat the same frozen base under the same population metrics and guardrails.
""",
            tag="agent-track-dpo",
        ),
        code(
            """
validation_outputs = {
    'qwen_base_selected_prompt': SFT_DIR / 'validation_zero_shot.parquet',
}
if RUN_SFT_ABLATION:
    validation_outputs['qwen_sft_selected_prompt'] = SFT_DIR / 'validation_sft.parquet'
if RUN_DPO_ABLATION:
    validation_outputs['qwen_dpo_selected_prompt'] = DPO_DIR / 'validation_dpo.parquet'

validation_report = DRIVE_ROOT / 'reports/frozen_validation_sft_dpo_scorecard.json'
command = [
    sys.executable, '-m', 'fraud_detection.cli', 'score-benchmark',
    '--benchmark-dir', str(BENCHMARK_DIR), '--split', 'validation',
    '--output', str(validation_report),
]
for name, output_path in validation_outputs.items():
    command.extend(['--system', f'{name}={output_path}'])
subprocess.run(command, check=True)
validation_scorecard = json.loads(validation_report.read_text())
display(pd.DataFrame(validation_scorecard['gate_results']).T)
print('Full-population validation scorecard:', validation_report)
""",
            tag="agent-track-dpo",
        ),
    ]
    notebook.cells[insert_at:insert_at] = dpo_cells

    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            cell.source = cell.source.replace("notebook 05 starts", "notebook 06 starts")
            cell.source = cell.source.replace("## 5. Optionally merge", "## 8. Optionally merge")
    notebook.cells[-1].source = """## Gate and next step

Require a complete base-9B validation result. Treat SFT and DPO as optional,
independent ablations; each needs a saved adapter, full validation output, high
parse success, and a frozen benchmark scorecard. Do not select a method from
training loss alone. If notebook 03's gate still justifies online outcome-based
post-training, continue to [notebook 06](06_rlvr_grpo.ipynb)."""
    notebook.metadata.setdefault("colab", {})["name"] = path.name
    nbf.write(notebook, path)


def update_later_notebooks() -> None:
    grpo_path = NOTEBOOKS / "06_rlvr_grpo.ipynb"
    grpo = nbf.read(grpo_path, as_version=4)
    grpo.cells[0].source = grpo.cells[0].source.replace(
        "# 05 —", "# 06 —"
    )
    for cell in grpo.cells:
        cell.source = cell.source.replace("notebook 03B", "notebook 03")
        cell.source = cell.source.replace("Notebook 03B", "Notebook 03")
        cell.source = cell.source.replace("notebook 04's runtime", "notebook 05's runtime")
        cell.source = cell.source.replace("for notebook 06", "for notebook 07")
    grpo.metadata.setdefault("colab", {})["name"] = grpo_path.name
    nbf.write(grpo, grpo_path)

    test_path = NOTEBOOKS / "07_frozen_evaluation.ipynb"
    test = nbf.read(test_path, as_version=4)
    test.cells[0].source = test.cells[0].source.replace(
        "# 06 —", "# 07 —"
    )
    for cell in test.cells:
        cell.source = cell.source.replace("notebook 03B", "notebook 03")
        cell.source = cell.source.replace("notebook 03C", "notebook 04")
        cell.source = cell.source.replace("notebook 05", "notebook 06")
    test.cells[7].source = """output_files = {
    name: path for name, (_, _, path) in model_runs.items()
}
optional_outputs = {
    'qwen_sft_selected_prompt': DRIVE_ROOT / 'artifacts/qwen-sft-ablation/test.parquet',
    'qwen_dpo_selected_prompt': DRIVE_ROOT / 'artifacts/qwen-dpo-ablation/test.parquet',
}
for name, output_path in optional_outputs.items():
    if output_path.exists():
        output_files[name] = output_path

missing = [str(output_path) for output_path in output_files.values() if not output_path.exists()]
if missing:
    raise FileNotFoundError('Generate the frozen test outputs first:\\n' + '\\n'.join(missing))
print({name: str(output_path) for name, output_path in output_files.items()})"""
    test.metadata.setdefault("colab", {})["name"] = test_path.name
    nbf.write(test, test_path)


if __name__ == "__main__":
    build_upstream_bundle_notebook()
    update_setup_and_routing()
    update_optional_notebooks()
    update_sft_dpo_notebook()
    update_later_notebooks()
    normalize_all(ROOT)
    harden_dataset_notebooks(ROOT)
