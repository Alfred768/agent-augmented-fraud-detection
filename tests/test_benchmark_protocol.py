from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fraud_detection.evaluation.benchmark import (
    freeze_benchmark,
    score_frozen_benchmark,
    verify_frozen_benchmark,
)
from fraud_detection.prompts.variants import cohort_sha256


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _freeze_fixture(tmp_path: Path) -> Path:
    root = Path(__file__).resolve().parents[1]
    spec = yaml.safe_load(
        (root / "configs/benchmarks/contextual_fraud_v1.yaml").read_text()
    )
    spec["dataset"]["expected_rows"] = 8
    spec["dataset"]["expected_fraud_rows"] = 4
    spec["dataset"]["expected_start"] = "2018-04-01"
    spec["dataset"]["expected_end"] = "2018-04-01"
    spec["uncertainty"]["replicates"] = 20
    spec["guardrails"]["maximum_review_rate"] = 0.50
    spec_path = tmp_path / "benchmark.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    times = pd.date_range("2018-04-01", periods=8, freq="h", tz="UTC")
    canonical = pd.DataFrame(
        {
            "transaction_id": [f"tx-{index}" for index in range(8)],
            "event_time": times,
            "customer_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "amount": [100, 200, 40, 50, 120, 180, 30, 60],
            "is_fraud": [1, 1, 0, 0, 1, 1, 0, 0],
        }
    )
    canonical_path = tmp_path / "canonical.parquet"
    canonical.to_parquet(canonical_path, index=False)

    predictions = canonical.copy()
    predictions["upstream_score"] = [0.95, 0.6, 0.5, 0.01, 0.95, 0.6, 0.5, 0.01]
    predictions["route_action"] = [
        "block",
        "review",
        "review",
        "allow",
        "block",
        "review",
        "review",
        "allow",
    ]
    predictions["split"] = ["validation"] * 4 + ["test"] * 4
    predictions_path = tmp_path / "review_predictions.parquet"
    predictions.drop(columns=["is_fraud"]).to_parquet(predictions_path, index=False)

    split_manifest = tmp_path / "split_manifest.json"
    router_policy = tmp_path / "router_policy.json"
    upstream_manifest = tmp_path / "artifact_manifest.json"
    selection_report = tmp_path / "prompt_selection.json"
    selected_prompt = tmp_path / "selected_prompt.json"
    _write_json(split_manifest, {"validation": {"rows": 4}, "test": {"rows": 4}})
    _write_json(router_policy, {"policy": {"block_threshold": 0.9}})
    _write_json(
        upstream_manifest,
        {"model_sha256": "model-hash", "configuration_sha256": "config-hash"},
    )
    model = {"id": "Qwen/Qwen3.5-9B", "revision": "0123456789abcdef"}
    _write_json(
        selection_report,
        {
            "decision": {"selected_prompt": "full_context_v2"},
            "model": model,
            "action_policy": {
                "block_at_or_above": spec["output_contract"]["block_at_or_above"]
            },
        },
    )
    validation_review_ids = ["tx-1", "tx-2"]
    _write_json(
        selected_prompt,
        {
            "selected_prompt": "full_context_v2",
            "prompt_version": "onramp-context-v2",
            "model": model,
            "selection_splits": ["validation"],
            "cohort_sha256": cohort_sha256(validation_review_ids),
            "guidance_sha256": "guidance-hash",
            "calibration_sha256": "calibration-hash",
            "post_training_recommendation": "run_post_training_experiment_with_the_selected_prompt",
            "block_at_or_above": spec["output_contract"]["block_at_or_above"],
        },
    )

    benchmark_dir = tmp_path / "benchmark"
    result = freeze_benchmark(
        spec_path=spec_path,
        canonical_data_path=canonical_path,
        predictions_path=predictions_path,
        split_manifest_path=split_manifest,
        router_policy_path=router_policy,
        upstream_artifact_manifest_path=upstream_manifest,
        prompt_selection_report_path=selection_report,
        selected_prompt_manifest_path=selected_prompt,
        output_dir=benchmark_dir,
    )
    assert result["verified"] is True
    return benchmark_dir


def test_freeze_separates_labels_and_hides_test_outcomes_from_manifest(
    tmp_path: Path,
) -> None:
    benchmark_dir = _freeze_fixture(tmp_path)
    manifest = json.loads((benchmark_dir / "benchmark_manifest.json").read_text())
    population = pd.read_parquet(benchmark_dir / "population.parquet")

    assert "is_fraud" not in population
    assert manifest["test_status"] == "procedurally_sealed"
    assert manifest["cohorts"]["validation"]["fraud_rows"] == 2
    assert "fraud_rows" not in manifest["cohorts"]["test"]
    assert manifest["cohorts"]["test"]["labels_exposed_in_manifest"] is False


def test_verify_detects_a_mutated_frozen_artifact(tmp_path: Path) -> None:
    benchmark_dir = _freeze_fixture(tmp_path)
    population_path = benchmark_dir / "population.parquet"
    population = pd.read_parquet(population_path)
    population.loc[0, "amount"] = 9999
    population.to_parquet(population_path, index=False)

    with pytest.raises(ValueError, match="hash mismatch"):
        verify_frozen_benchmark(benchmark_dir)


def test_test_scoring_requires_explicit_unseal(tmp_path: Path) -> None:
    benchmark_dir = _freeze_fixture(tmp_path)
    outputs = pd.DataFrame(
        {
            "transaction_id": ["tx-5", "tx-6"],
            "response": ["RISK_LEVEL: 5", "RISK_LEVEL: 1"],
            "latency_s": [0.1, 0.1],
            "prompt_tokens": [100, 100],
            "prompt_version": ["onramp-context-v2"] * 2,
            "model": ["Qwen/Qwen3.5-9B"] * 2,
            "revision": ["0123456789abcdef"] * 2,
        }
    )
    with pytest.raises(PermissionError, match="procedurally sealed"):
        score_frozen_benchmark(
            benchmark_dir=benchmark_dir,
            outputs_by_system={"qwen_base_selected_prompt": outputs},
            split="test",
        )


def test_validation_score_uses_full_population_and_paired_bootstrap(
    tmp_path: Path,
) -> None:
    benchmark_dir = _freeze_fixture(tmp_path)
    outputs = pd.DataFrame(
        {
            "transaction_id": ["tx-1", "tx-2"],
            "response": ["RISK_LEVEL: 5", "RISK_LEVEL: 1"],
            "latency_s": [0.1, 0.2],
            "prompt_tokens": [100, 120],
            "prompt_version": ["onramp-context-v2"] * 2,
            "model": ["Qwen/Qwen3.5-9B"] * 2,
            "revision": ["0123456789abcdef"] * 2,
        }
    )
    report = score_frozen_benchmark(
        benchmark_dir=benchmark_dir,
        outputs_by_system={"qwen_base_selected_prompt": outputs},
        split="validation",
    )

    assert report["benchmark"]["population_rows"] == 4
    assert report["review_transaction_count"] == 2
    assert report["variants"]["qwen_base_selected_prompt"]["population"]["recall"] == 1.0
    assert report["gate_results"]["qwen_base_selected_prompt"]["passed"] is True
    assert report["uncertainty"]["replicates"] == 20


def test_successful_test_score_is_logged_and_cannot_be_reopened(tmp_path: Path) -> None:
    benchmark_dir = _freeze_fixture(tmp_path)
    outputs = pd.DataFrame(
        {
            "transaction_id": ["tx-5", "tx-6"],
            "response": ["RISK_LEVEL: 5", "RISK_LEVEL: 1"],
            "latency_s": [0.1, 0.2],
            "prompt_tokens": [100, 120],
            "prompt_version": ["onramp-context-v2"] * 2,
            "model": ["Qwen/Qwen3.5-9B"] * 2,
            "revision": ["0123456789abcdef"] * 2,
        }
    )
    report = score_frozen_benchmark(
        benchmark_dir=benchmark_dir,
        outputs_by_system={"qwen_base_selected_prompt": outputs},
        split="test",
        unseal_test=True,
    )
    assert report["benchmark"]["test_unsealed"] is True
    assert (benchmark_dir / "test_access_log.jsonl").is_file()

    with pytest.raises(PermissionError, match="already been opened"):
        score_frozen_benchmark(
            benchmark_dir=benchmark_dir,
            outputs_by_system={"qwen_base_selected_prompt": outputs},
            split="test",
            unseal_test=True,
        )
