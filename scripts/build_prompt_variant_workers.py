"""Generate one independent Colab worker for each non-baseline prompt variant."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from colab_bootstrap import COLAB_BOOTSTRAP


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    "history_guidance_v1",
    "full_context_v1",
    "full_context_v2",
    "full_context_v3",
)


WORKER_CODE = '''import hashlib
import json
import subprocess
import sys

import pandas as pd

VARIANT_NAME = '__VARIANT__'
MAX_PROMPT_LENGTH = 16384  # Evaluation guardrail; never truncates a prompt.
PROMPT_DIR = DRIVE_ROOT / 'data/processed/prompt-variants'
OUTPUT_DIR = DRIVE_ROOT / 'artifacts/prompt-engineering'

reference_output = OUTPUT_DIR / 'current_only_v0-validation.parquet'
reference_checkpoint = OUTPUT_DIR / 'current_only_v0-validation.partial.jsonl'
if reference_output.exists():
    reference = pd.read_parquet(reference_output, columns=['model', 'revision']).iloc[0]
elif reference_checkpoint.exists():
    with reference_checkpoint.open(encoding='utf-8') as handle:
        first_line = handle.readline()
    if not first_line:
        raise RuntimeError('Main notebook 03 has not saved its first 100 inference rows yet')
    reference = json.loads(first_line)
else:
    raise FileNotFoundError('Run current_only_v0 in main notebook 03 until its first checkpoint appears')
MODEL_ID = str(reference['model'])
MODEL_REVISION = str(reference['revision'])

manifest_path = PROMPT_DIR / 'manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
if manifest['splits'] != ['validation']:
    raise ValueError('Prompt variants must use the validation split only')
expected = manifest['variants'][VARIANT_NAME]
prompts = PROMPT_DIR / f'{VARIANT_NAME}.jsonl'
digest = hashlib.sha256()
with prompts.open('rb') as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(chunk)
if digest.hexdigest() != expected['file_sha256']:
    raise ValueError(f'{VARIANT_NAME}: prompt file differs from the frozen manifest')

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output = OUTPUT_DIR / f'{VARIANT_NAME}-validation.parquet'
print('Variant:', VARIANT_NAME)
print('Model:', MODEL_ID)
print('Commit:', MODEL_REVISION)
print('Expected rows:', expected['rows'])
print('Maximum input tokens:', MAX_PROMPT_LENGTH)
checkpoint = output.with_suffix('.partial.jsonl')
if output.exists():
    print('Final output already exists:', output)
elif checkpoint.exists():
    with checkpoint.open('rb') as handle:
        saved_rows = sum(chunk.count(b'\\n') for chunk in iter(lambda: handle.read(1024 * 1024), b''))
    print(f'Resuming checkpoint: {saved_rows:,}/{expected["rows"]:,} completed rows at {checkpoint}')
else:
    print('No checkpoint yet; inference will start from row 1.')
print('Run the next cell to generate or verify the final output.')
'''

RUN_CODE = '''process = subprocess.Popen([
    sys.executable, str(PROJECT_ROOT / 'scripts/evaluate_qwen.py'),
    '--model', MODEL_ID, '--revision', MODEL_REVISION,
    '--prompts', str(prompts), '--split', 'validation',
    '--output', str(output), '--limit', '0',
    '--max-prompt-length', str(MAX_PROMPT_LENGTH),
], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in process.stdout:
    print(line, end='', flush=True)
if process.wait() != 0:
    raise RuntimeError(f'{VARIANT_NAME} inference failed; see its traceback above')

result = pd.read_parquet(
    output, columns=['transaction_id', 'model', 'revision', 'prompt_sha256']
)
if (
    len(result) != expected['rows']
    or not result['transaction_id'].astype(str).is_unique
    or not result['model'].eq(MODEL_ID).all()
    or not result['revision'].eq(MODEL_REVISION).all()
    or not result['prompt_sha256'].eq(expected['file_sha256']).all()
):
    raise ValueError(f'{VARIANT_NAME}: completed output failed provenance checks')
print(f'Completed {VARIANT_NAME}: {len(result):,} rows at {output}')
'''


def build_worker(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown prompt worker variant: {variant}")
    name = f"03_worker_{variant}.ipynb"
    notebook = nbf.v4.new_notebook(
        cells=[
            nbf.v4.new_markdown_cell(
                f"# Prompt inference worker — `{variant}`\n\n"
                "Run this notebook in its own GPU runtime. Main notebook 03 must first "
                "render the validation prompt files and `manifest.json`. "
                "This worker reads those files and writes only its own output and checkpoint "
                "under `artifacts/prompt-engineering/`. It reads the model ID and commit "
                "from the main notebook's first checkpoint or completed output. The final "
                "comparison runs in main notebook 03 after all declared "
                "outputs are complete."
            ),
            nbf.v4.new_code_cell(
                COLAB_BOOTSTRAP
                + "\n\nsubprocess.run([sys.executable, '-m', 'pip', 'install', "
                "'-q', 'transformers>=5.18,<6', 'accelerate>=1'], check=True)"
            ),
            nbf.v4.new_code_cell(WORKER_CODE.replace("__VARIANT__", variant)),
            nbf.v4.new_code_cell(RUN_CODE),
        ],
        metadata={
            "colab": {"name": name},
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
    )
    nbf.write(notebook, ROOT / "notebooks" / name)


def build() -> None:
    for variant in VARIANTS:
        build_worker(variant)


if __name__ == "__main__":
    build()
