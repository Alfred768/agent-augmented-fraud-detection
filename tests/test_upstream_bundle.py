from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.upstream.bundle import (
    freeze_upstream_bundle,
    install_upstream_bundle,
    verify_upstream_bundle,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    project_root = Path(__file__).resolve().parents[1]
    config = project_root / "configs/upstream/ieee_cis_v1.yaml"
    workspace = tmp_path / "workspace"
    canonical = pd.DataFrame(
        {
            "transaction_id": ["a", "b", "c"],
            "event_time": pd.date_range("2026-01-01", periods=3, tz="UTC"),
            "customer_id": ["one", "two", "three"],
            "amount": [10.0, 20.0, 30.0],
            "is_fraud": [0, 1, 0],
        }
    )
    canonical_path = workspace / "data/canonical/ieee-cis-vesta-v1.parquet"
    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_parquet(canonical_path, index=False)
    _write_json(canonical_path.with_suffix(".manifest.json"), {"rows": 3})

    predictions = canonical.copy()
    predictions["upstream_score"] = [0.01, 0.5, 0.95]
    predictions["route_action"] = ["allow", "review", "block"]
    predictions["split"] = ["train_oof", "validation", "test"]
    artifact_dir = workspace / "artifacts/traditional/public"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    predictions.drop(columns=["is_fraud"]).to_parquet(
        artifact_dir / "review_predictions.parquet", index=False
    )
    for name in [
        "split_manifest.json",
        "router_policy.json",
        "artifact_manifest.json",
        "metrics.json",
    ]:
        _write_json(artifact_dir / name, {"name": name})
    return workspace, config


def test_freeze_verify_and_install_upstream_bundle(tmp_path: Path) -> None:
    workspace, config = _workspace(tmp_path)
    bundle = tmp_path / "bundle"
    frozen = freeze_upstream_bundle(
        config_path=config, workspace_root=workspace, output_dir=bundle
    )
    assert frozen["verified"] is True
    assert frozen["prediction_rows"] == 3

    installed_root = tmp_path / "installed"
    installed = install_upstream_bundle(
        bundle_dir=bundle, workspace_root=installed_root
    )
    assert set(installed["installed"]) == {
        "canonical_dataset",
        "canonical_manifest",
        "review_predictions",
        "split_manifest",
        "router_policy",
        "upstream_artifact_manifest",
        "upstream_metrics",
    }
    second = install_upstream_bundle(bundle_dir=bundle, workspace_root=installed_root)
    assert second["installed"] == []
    assert len(second["reused"]) == 7


def test_verify_rejects_bundle_mutation(tmp_path: Path) -> None:
    workspace, config = _workspace(tmp_path)
    bundle = tmp_path / "bundle"
    freeze_upstream_bundle(config_path=config, workspace_root=workspace, output_dir=bundle)
    router = bundle / "artifacts/traditional/public/router_policy.json"
    _write_json(router, {"changed": True})

    with pytest.raises(ValueError, match="hash mismatch"):
        verify_upstream_bundle(bundle)


def test_freeze_rejects_labels_in_public_predictions(tmp_path: Path) -> None:
    workspace, config = _workspace(tmp_path)
    prediction_path = workspace / "artifacts/traditional/public/review_predictions.parquet"
    predictions = pd.read_parquet(prediction_path)
    predictions["is_fraud"] = [0, 1, 0]
    predictions.to_parquet(prediction_path, index=False)
    with pytest.raises(ValueError, match="must not contain outcome labels"):
        freeze_upstream_bundle(
            config_path=config, workspace_root=workspace, output_dir=tmp_path / "bundle"
        )


def test_install_refuses_to_replace_different_artifact(tmp_path: Path) -> None:
    workspace, config = _workspace(tmp_path)
    bundle = tmp_path / "bundle"
    freeze_upstream_bundle(config_path=config, workspace_root=workspace, output_dir=bundle)
    installed_root = tmp_path / "installed"
    destination = installed_root / "artifacts/traditional/public/router_policy.json"
    _write_json(destination, {"different": True})

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        install_upstream_bundle(bundle_dir=bundle, workspace_root=installed_root)
