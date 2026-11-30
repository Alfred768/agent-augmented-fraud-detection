# Colab and remote-GPU operating guide

Colab is the notebook interface for this course; it is not a fixed hardware assumption. Select a runtime that satisfies the stage. If Colab does not offer the required GPU, keep the same notebook and launch the job on a compatible cloud GPU rather than silently changing the model.

## Independent notebook sessions

Do not depend on Python variables, installed packages, or `/content` files created
by another notebook. Every project notebook starts with the same bootstrap: it
mounts Drive, clones or fast-forwards the repository, installs the package into the
current kernel environment, and records the actual commit. Stages exchange durable
files through Google Drive.

Notebook 00 explains and diagnoses this setup; it is not a prerequisite runtime
whose in-memory state must survive for notebooks 01–07 or the OPTIONAL track.

## Canonical runtime profiles

| Stage | Required profile | Status |
|---|---|---|
| Frozen upstream verification, routing, benchmark freeze | CPU with at least 16GB RAM | Default Agent-track recommendation |
| Optional data, features, and tree-model rebuild | CPU with at least 16GB RAM | Optional foundation-track recommendation |
| Qwen3.5-9B benchmark | L40S 48GB or another verified profile that fits the frozen prompt/batch settings | Project recommendation |
| Qwen3.5-9B RLVR/GRPO with LoRA | One NVIDIA RTX PRO 6000 96GB | Coinbase-published training profile |
| Production serving | L40S, Ray Serve/vLLM, 2–8 replicas | Coinbase-published serving profile |

A paid Colab A100 runtime or an external VM may be used if it satisfies a specific experiment. Do not describe a different GPU as an exact hardware reproduction. Record the actual device, VRAM, region, image, driver, CUDA version, framework commits, wall time, and cost.

Smaller Qwen models may be used to debug imports, the parser, or the reward environment. Their outputs belong in a `debug-only` run and cannot satisfy the 9B evaluation gate.

## Persistence layout

Mount Drive or attach equivalent durable object storage:

```text
fraud-detection-reproduction/
  upstream/fraud-handbook-upstream-v1/
  data/
    raw/<source>/<snapshot>/
    canonical/<schema-version>/
    features/<feature-version>/
  artifacts/
    traditional/<run-id>/
    qwen-base/<run-id>/
    qwen-sft-ablation/<run-id>/
    qwen-dpo-ablation/<run-id>/
    qwen-grpo/<run-id>/
    merged/<run-id>/
  reports/<run-id>/
  manifests/<run-id>/
  deployment/<release-id>/
```

Keep temporary rollout files and model caches on fast local disk. Synchronize checkpoints and manifests at declared intervals; never rely on the lifetime of a notebook VM.

## Standard first cell

```python
from google.colab import drive
drive.mount("/content/drive")

import importlib
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/Alfred768/agent-augmented-fraud-detection.git"
PROJECT_ROOT = Path("/content/agent-augmented-fraud-detection")
DRIVE_ROOT = Path("/content/drive/MyDrive/fraud-detection-reproduction")

if (PROJECT_ROOT / ".git").exists():
    subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "pull", "--ff-only"],
        check=True,
    )
elif PROJECT_ROOT.exists():
    raise RuntimeError(f"{PROJECT_ROOT} exists but is not a Git repository")
else:
    subprocess.run(["git", "clone", REPO_URL, str(PROJECT_ROOT)], check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", f"{PROJECT_ROOT}[dev]"],
    check=True,
)

source_root = str(PROJECT_ROOT / "src")
if source_root not in sys.path:
    sys.path.insert(0, source_root)
importlib.invalidate_caches()

for path in [
    "upstream", "data/raw", "data/interim", "data/processed",
    "artifacts", "reports", "run-manifests",
]:
    (DRIVE_ROOT / path).mkdir(parents=True, exist_ok=True)

GIT_COMMIT = subprocess.check_output(
    ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
    text=True,
).strip()
print(PROJECT_ROOT, GIT_COMMIT, DRIVE_ROOT)
```

The canonical bootstrap source used to normalize generated notebooks is
`scripts/colab_bootstrap.py`; update that source rather than editing ten divergent
copies by hand.

Use Colab Secrets, the cloud provider's secret manager, or workload identity for credentials. Never store API tokens in a cell, notebook output, Git, a prompt dataset, or a model artifact.

## Reproducibility manifest

Every run must save:

- repository commit and dirty-state indicator;
- immutable data snapshot ID, schema version, and checksums;
- split manifest and routed transaction IDs;
- model ID and exact model revision;
- tokenizer revision and chat template hash;
- prompt, parser, reward, router, rules, feature, and policy versions;
- Python/package freeze plus SkyRL, Megatron, Ray, and vLLM commits;
- device name, VRAM, driver, CUDA, region, and container digest;
- random seeds, all hyperparameters, start/end time, and actual cost;
- parent checkpoint and output artifact checksums.

Notebook output is provisional until the notebook runs from top to bottom in a fresh environment against a frozen snapshot.

## Environment separation

Use separate runtimes or immutable images for:

1. CPU data/model development;
2. Transformers/TRL SFT and DPO ablations;
3. SkyRL/Megatron/vLLM GRPO;
4. Ray Serve/vLLM serving and load testing.

Do not mutate one long-lived runtime through incompatible CUDA stacks and then call the result reproducible.

## Memory and failure policy

For the canonical 9B run, preserve the model and task first. Address out-of-memory failures in this order:

1. verify the intended 96GB device and that no stale process holds memory;
2. reduce rollout concurrency or micro-batch size;
3. increase gradient accumulation to recover the intended effective batch;
4. enable documented activation checkpointing or supported memory optimizations;
5. shorten only the history portion of the prompt and record a new prompt version;
6. change LoRA rank only as a new hyperparameter experiment;
7. move to a larger/multi-GPU profile and record the topology.

Switching to a smaller model is a separate debug experiment, not memory triage for the canonical run.

When a job is interrupted, resume only from a checkpoint whose optimizer, scheduler, RNG, data position, and configuration are all restorable. Otherwise begin a new run ID and document the partial run.

