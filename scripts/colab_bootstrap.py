"""Apply the shared, standalone Colab bootstrap to every project notebook."""

from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf


REPO_URL = "https://github.com/Alfred768/agent-augmented-fraud-detection.git"
COLAB_PROJECT_ROOT = "/content/agent-augmented-fraud-detection"
DRIVE_WORKSPACE_ROOT = "/content/drive/MyDrive/fraud-detection-reproduction"

BOOTSTRAP_START = "# --- Colab bootstrap: start ---"
BOOTSTRAP_END = "# --- Colab bootstrap: end ---"

COLAB_BOOTSTRAP = f"""{BOOTSTRAP_START}
from google.colab import drive

drive.mount('/content/drive')

import importlib
import subprocess
import sys
from pathlib import Path

REPO_URL = '{REPO_URL}'
PROJECT_ROOT = Path('{COLAB_PROJECT_ROOT}')
DRIVE_ROOT = Path('{DRIVE_WORKSPACE_ROOT}')

if (PROJECT_ROOT / '.git').exists():
    subprocess.run(
        ['git', '-C', str(PROJECT_ROOT), 'pull', '--ff-only'],
        check=True,
    )
elif PROJECT_ROOT.exists():
    raise RuntimeError(f'{{PROJECT_ROOT}} exists but is not a Git repository')
else:
    subprocess.run(['git', 'clone', REPO_URL, str(PROJECT_ROOT)], check=True)

subprocess.run(
    [sys.executable, '-m', 'pip', 'install', f'{{PROJECT_ROOT}}[dev]'],
    check=True,
)

# Make the src-layout package visible immediately in the running notebook kernel.
source_root = str(PROJECT_ROOT / 'src')
if source_root not in sys.path:
    sys.path.insert(0, source_root)
importlib.invalidate_caches()

for relative_path in [
    'upstream', 'data/raw', 'data/interim', 'data/processed',
    'artifacts', 'reports', 'run-manifests',
]:
    (DRIVE_ROOT / relative_path).mkdir(parents=True, exist_ok=True)

assert (PROJECT_ROOT / 'src/fraud_detection/__init__.py').exists()
GIT_COMMIT = subprocess.check_output(
    ['git', '-C', str(PROJECT_ROOT), 'rev-parse', 'HEAD'], text=True
).strip()
print('Project:', PROJECT_ROOT)
print('Commit:', GIT_COMMIT)
print('Drive workspace:', DRIVE_ROOT)
{BOOTSTRAP_END}"""


def _remove_existing_bootstrap(source: str) -> str:
    pattern = re.compile(
        rf"{re.escape(BOOTSTRAP_START)}.*?{re.escape(BOOTSTRAP_END)}\n?",
        flags=re.DOTALL,
    )
    return pattern.sub("", source)


def _remove_legacy_setup(source: str) -> str:
    source = _remove_existing_bootstrap(source)
    source = source.replace("REPO_ROOT", "PROJECT_ROOT")

    filtered: list[str] = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped == "from google.colab import drive":
            continue
        if stripped in {"drive.mount('/content/drive')", 'drive.mount("/content/drive")'}:
            continue
        if re.fullmatch(
            r"(PROJECT_ROOT|DRIVE_ROOT) = Path\(['\"]/content/.*['\"]\)",
            stripped,
        ):
            continue
        if "Run notebook 00 or restore the repository" in stripped:
            continue
        if (
            "subprocess.run([sys.executable, '-m', 'pip', 'install'" in stripped
            and "PROJECT_ROOT" in stripped
        ):
            continue
        filtered.append(line)

    cleaned = "\n".join(filtered).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def normalize_notebook(path: Path) -> None:
    """Make one notebook independent of state created by another notebook."""

    notebook = nbf.read(path, as_version=4)
    first_code_index = next(
        index for index, cell in enumerate(notebook.cells) if cell.cell_type == "code"
    )

    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = _remove_legacy_setup(cell.source)
        elif cell.cell_type == "markdown":
            cell.source = cell.source.replace(
                "/content/Fintuning_Fraud_Detection",
                COLAB_PROJECT_ROOT,
            )
            cell.source = cell.source.replace(
                "Run notebook 00 first. ",
                "This notebook bootstraps a fresh Colab session independently. ",
            )
            cell.source = cell.source.replace(
                "Run notebook 00 first.",
                "This notebook bootstraps a fresh Colab session independently.",
            )

    first_code = notebook.cells[first_code_index]
    if path.name == "00_colab_setup.ipynb":
        first_code.source = COLAB_BOOTSTRAP
        for cell in notebook.cells:
            if cell.get("id") == "e93c022b":
                cell.source = """# The shared bootstrap above cloned and installed the repository.
assert (PROJECT_ROOT / 'pyproject.toml').exists()
assert (PROJECT_ROOT / 'src/fraud_detection/__init__.py').exists()
print('Repository bootstrap verified at', PROJECT_ROOT)"""
    else:
        notebook_specific_setup = _remove_legacy_setup(first_code.source)
        first_code.source = COLAB_BOOTSTRAP
        if notebook_specific_setup:
            first_code.source += "\n\n" + notebook_specific_setup

    notebook.metadata.setdefault("colab", {})["name"] = path.name
    nbf.validate(notebook)
    nbf.write(notebook, path)


def normalize_all(root: Path) -> None:
    for path in sorted((root / "notebooks").rglob("*.ipynb")):
        normalize_notebook(path)


if __name__ == "__main__":
    normalize_all(Path(__file__).resolve().parents[1])
