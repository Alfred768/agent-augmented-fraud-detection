from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

MANIFEST_NAME = "upstream_bundle_manifest.json"


def load_bundle_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required = {"schema_version", "bundle_id", "required_files", "contract"}
    if not isinstance(config, dict):
        raise TypeError("Upstream bundle config must be a mapping")
    if missing := required - set(config):
        raise ValueError(f"Upstream bundle config is missing: {sorted(missing)}")
    if int(config["schema_version"]) != 1:
        raise ValueError("Only upstream bundle schema_version 1 is supported")
    return config


def freeze_upstream_bundle(
    *,
    config_path: str | Path,
    workspace_root: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Copy the frozen traditional-stack artifacts into a portable bundle."""
    config_path = Path(config_path)
    workspace_root = Path(workspace_root)
    output_dir = Path(output_dir)
    config = load_bundle_config(config_path)
    if output_dir.resolve() == workspace_root.resolve():
        raise ValueError("Bundle output must not overwrite the workspace root")

    records: dict[str, dict[str, Any]] = {}
    for logical_name, relative_value in config["required_files"].items():
        relative_path = Path(relative_value)
        source = workspace_root / relative_path
        if not source.is_file():
            raise FileNotFoundError(f"Missing upstream artifact {logical_name}: {source}")
        destination = output_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        records[logical_name] = _file_record(destination, relative_to=output_dir)

    _validate_prediction_contract(
        output_dir / config["required_files"]["review_predictions"], config["contract"]
    )
    manifest = {
        "schema_version": 1,
        "bundle_id": config["bundle_id"],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": sha256_file(config_path),
        "source_config": str(config_path.resolve()),
        "files": records,
        "contract": config["contract"],
    }
    manifest_path = output_dir / MANIFEST_NAME
    _write_json(manifest_path, manifest)
    return verify_upstream_bundle(output_dir)


def verify_upstream_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Verify every frozen file and the routing/prediction contract."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Upstream bundle manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported upstream bundle manifest version")

    for logical_name, record in manifest["files"].items():
        path = bundle_dir / record["relative_path"]
        if not path.is_file():
            raise FileNotFoundError(f"Bundle file {logical_name} is missing: {path}")
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Bundle file {logical_name} hash mismatch")

    prediction_record = manifest["files"]["review_predictions"]
    predictions_path = bundle_dir / prediction_record["relative_path"]
    prediction_rows = _validate_prediction_contract(
        predictions_path, manifest["contract"]
    )
    return {
        "bundle_id": manifest["bundle_id"],
        "verified": True,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "files": len(manifest["files"]),
        "prediction_rows": prediction_rows,
    }


def install_upstream_bundle(
    *,
    bundle_dir: str | Path,
    workspace_root: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Install a verified bundle into the stable Drive paths used downstream."""
    bundle_dir = Path(bundle_dir)
    workspace_root = Path(workspace_root)
    verification = verify_upstream_bundle(bundle_dir)
    manifest = json.loads((bundle_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    installed: list[str] = []
    reused: list[str] = []
    for logical_name, record in manifest["files"].items():
        source = bundle_dir / record["relative_path"]
        destination = workspace_root / record["relative_path"]
        if destination.exists():
            if sha256_file(destination) == record["sha256"]:
                reused.append(logical_name)
                continue
            if not overwrite:
                raise FileExistsError(
                    f"Refusing to replace different artifact {destination}; "
                    "pass overwrite=True only for an intentional bundle reinstall"
                )
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        if sha256_file(destination) != record["sha256"]:
            raise OSError(f"Installed artifact failed hash verification: {destination}")
        installed.append(logical_name)
    return {**verification, "installed": installed, "reused": reused}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_prediction_contract(path: Path, contract: dict[str, Any]) -> int:
    required_columns = set(contract["prediction_columns"])
    # Read schema without materializing prediction rows.
    import pyarrow.parquet as pq

    schema_columns = set(pq.ParquetFile(path).schema.names)
    if "is_fraud" in schema_columns or "ground_truth" in schema_columns:
        raise ValueError("Review predictions must not contain outcome labels")
    predictions = pd.read_parquet(path, columns=sorted(required_columns))
    if missing := required_columns - set(predictions):
        raise ValueError(f"Review predictions are missing columns: {sorted(missing)}")
    if predictions["transaction_id"].astype(str).duplicated().any():
        raise ValueError("Review predictions contain duplicate transaction IDs")
    observed_actions = set(predictions["route_action"].dropna().astype(str))
    allowed_actions = set(contract["allowed_route_actions"])
    if not observed_actions <= allowed_actions:
        raise ValueError(f"Unexpected route actions: {sorted(observed_actions - allowed_actions)}")
    observed_splits = set(predictions["split"].dropna().astype(str))
    required_splits = set(contract["required_splits"])
    if not required_splits <= observed_splits:
        raise ValueError(f"Review predictions are missing splits: {sorted(required_splits - observed_splits)}")
    return len(predictions)


def _file_record(path: Path, *, relative_to: Path) -> dict[str, Any]:
    return {
        "relative_path": str(path.relative_to(relative_to)),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
