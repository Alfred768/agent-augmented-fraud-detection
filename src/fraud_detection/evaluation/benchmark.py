from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from fraud_detection.evaluation.llm import attach_llm_decisions
from fraud_detection.evaluation.pipeline import combine_policy_decisions
from fraud_detection.evaluation.prompt_experiments import evaluate_prompt_variants
from fraud_detection.evaluation.uncertainty import (
    paired_group_bootstrap,
    summarize_bootstrap,
)
from fraud_detection.prompts.variants import cohort_sha256

POPULATION_COLUMNS = [
    "transaction_id",
    "event_time",
    "customer_id",
    "amount",
    "upstream_score",
    "route_action",
    "split",
]
LABEL_COLUMNS = ["transaction_id", "is_fraud"]


def load_benchmark_spec(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate the machine-readable benchmark contract."""
    spec_path = Path(path)
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "benchmark_id",
        "dataset",
        "cohort",
        "split",
        "systems",
        "output_contract",
        "metrics",
        "guardrails",
        "uncertainty",
        "artifacts",
    }
    if not isinstance(spec, dict) or (missing := required - set(spec)):
        raise ValueError(f"Benchmark spec is missing sections: {sorted(missing)}")
    if int(spec["schema_version"]) != 1:
        raise ValueError("Only benchmark schema_version 1 is supported")
    if spec["cohort"]["prompt_selection_split"] == spec["cohort"]["final_evaluation_split"]:
        raise ValueError("Prompt selection and final evaluation must use different splits")
    return spec


def freeze_benchmark(
    *,
    spec_path: str | Path,
    canonical_data_path: str | Path,
    predictions_path: str | Path,
    split_manifest_path: str | Path,
    router_policy_path: str | Path,
    upstream_artifact_manifest_path: str | Path,
    prompt_selection_report_path: str | Path,
    selected_prompt_manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Freeze cohorts, policy, prompt identity, metrics, and procedural test seal.

    The function deliberately separates model-visible population columns from labels.
    Test labels still exist locally because this is a public benchmark, but the scorer
    refuses to open them without an explicit ``unseal_test`` flag.
    """
    spec_path = Path(spec_path)
    canonical_data_path = Path(canonical_data_path)
    predictions_path = Path(predictions_path)
    split_manifest_path = Path(split_manifest_path)
    router_policy_path = Path(router_policy_path)
    upstream_artifact_manifest_path = Path(upstream_artifact_manifest_path)
    prompt_selection_report_path = Path(prompt_selection_report_path)
    selected_prompt_manifest_path = Path(selected_prompt_manifest_path)
    output_dir = Path(output_dir)
    spec = load_benchmark_spec(spec_path)

    source_paths = {
        "spec": spec_path,
        "canonical_dataset": canonical_data_path,
        "review_predictions": predictions_path,
        "split_manifest": split_manifest_path,
        "router_policy": router_policy_path,
        "upstream_artifact_manifest": upstream_artifact_manifest_path,
        "prompt_selection_report": prompt_selection_report_path,
        "selected_prompt_manifest": selected_prompt_manifest_path,
    }
    for name, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required benchmark input {name} does not exist: {path}")

    split_manifest = _read_json(split_manifest_path)
    router_policy = _read_json(router_policy_path)
    upstream_manifest = _read_json(upstream_artifact_manifest_path)
    selection_report = _read_json(prompt_selection_report_path)
    selected_prompt = _read_json(selected_prompt_manifest_path)
    _validate_prompt_selection(spec, selection_report, selected_prompt)

    predictions = pd.read_parquet(predictions_path)
    required_prediction_columns = set(POPULATION_COLUMNS)
    if missing := required_prediction_columns - set(predictions):
        raise ValueError(f"Review predictions are missing columns: {sorted(missing)}")
    if "is_fraud" in predictions or "ground_truth" in predictions:
        raise ValueError("Model-visible review predictions must not contain labels")
    predictions = predictions[POPULATION_COLUMNS].copy()
    predictions["transaction_id"] = predictions["transaction_id"].astype(str)
    predictions["event_time"] = pd.to_datetime(predictions["event_time"], utc=True)
    _validate_prediction_population(spec, predictions)
    predictions = _validate_against_canonical(spec, canonical_data_path, predictions)

    benchmark_splits = list(spec["cohort"]["source_splits"])
    population = predictions.loc[predictions["split"].isin(benchmark_splits)].copy()
    population = population.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)
    if set(population["split"].unique()) != set(benchmark_splits):
        raise ValueError("Predictions must contain every benchmark source split")
    _validate_frozen_cohorts(
        spec, population, split_manifest, selection_report, selected_prompt
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    population_path = output_dir / spec["artifacts"]["population"]
    population[POPULATION_COLUMNS].to_parquet(population_path, index=False)
    label_paths: dict[str, Path] = {}
    for split_name, artifact_key in [
        (spec["cohort"]["prompt_selection_split"], "validation_labels"),
        (spec["cohort"]["final_evaluation_split"], "sealed_test_labels"),
    ]:
        path = output_dir / spec["artifacts"][artifact_key]
        population.loc[population["split"].eq(split_name), LABEL_COLUMNS].to_parquet(
            path, index=False
        )
        label_paths[split_name] = path

    metric_contract = {
        "benchmark_id": spec["benchmark_id"],
        "metrics": spec["metrics"],
        "guardrails": spec["guardrails"],
        "uncertainty": spec["uncertainty"],
        "output_contract": spec["output_contract"],
    }
    metric_contract_path = output_dir / spec["artifacts"]["metric_contract"]
    _write_json(metric_contract_path, metric_contract)

    selection_split = spec["cohort"]["prompt_selection_split"]
    final_split = spec["cohort"]["final_evaluation_split"]
    split_summary = {
        selection_split: _split_summary(population, selection_split, expose_labels=True),
        final_split: _split_summary(population, final_split, expose_labels=False),
    }
    generated_artifacts = {
        "population": _artifact_record(population_path),
        "validation_labels": _artifact_record(label_paths[selection_split]),
        "sealed_test_labels": _artifact_record(label_paths[final_split]),
        "metric_contract": _artifact_record(metric_contract_path),
    }
    manifest = {
        "schema_version": 1,
        "benchmark_id": spec["benchmark_id"],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": sha256_file(spec_path),
        "source_artifacts": {
            name: _artifact_record(path) for name, path in source_paths.items()
        },
        "generated_artifacts": generated_artifacts,
        "dataset": {
            "dataset_id": spec["dataset"]["dataset_id"],
            "canonical_rows": int(spec["dataset"]["expected_rows"]),
            "canonical_sha256": sha256_file(canonical_data_path),
        },
        "cohorts": split_summary,
        "prompt": {
            "selected_prompt": selected_prompt["selected_prompt"],
            "prompt_version": selected_prompt["prompt_version"],
            "model": selected_prompt["model"],
            "guidance_sha256": selected_prompt["guidance_sha256"],
            "calibration_sha256": selected_prompt["calibration_sha256"],
            "selection_cohort_sha256": selected_prompt["cohort_sha256"],
            "post_training_recommendation": selected_prompt[
                "post_training_recommendation"
            ],
        },
        "upstream": {
            "router_policy": router_policy.get("policy", router_policy),
            "artifact_manifest_sha256": sha256_file(upstream_artifact_manifest_path),
            "model_sha256": upstream_manifest.get("model_sha256"),
            "configuration_sha256": upstream_manifest.get("configuration_sha256"),
        },
        "policy": spec["output_contract"],
        "test_status": "procedurally_sealed",
        "test_access_rule": "score-benchmark requires --unseal-test after all choices are frozen",
        "split_manifest": split_manifest,
    }
    manifest_path = output_dir / spec["artifacts"]["manifest"]
    _write_json(manifest_path, manifest)
    verification = verify_frozen_benchmark(output_dir)
    return {"manifest": str(manifest_path), **verification}


def verify_frozen_benchmark(benchmark_dir: str | Path) -> dict[str, Any]:
    """Verify generated hashes, cohort identity, split separation, and test seal layout."""
    benchmark_dir = Path(benchmark_dir)
    manifest_path = benchmark_dir / "benchmark_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")
    manifest = _read_json(manifest_path)
    for name, record in manifest["source_artifacts"].items():
        path = Path(record["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Benchmark source {name} is missing: {path}")
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Benchmark source {name} hash mismatch")
    for name, record in manifest["generated_artifacts"].items():
        path = Path(record["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Frozen artifact {name} is missing: {path}")
        actual = sha256_file(path)
        if actual != record["sha256"]:
            raise ValueError(f"Frozen artifact {name} hash mismatch")

    population_path = Path(manifest["generated_artifacts"]["population"]["path"])
    population = pd.read_parquet(population_path)
    if missing := set(POPULATION_COLUMNS) - set(population):
        raise ValueError(f"Frozen population is missing columns: {sorted(missing)}")
    if "is_fraud" in population:
        raise ValueError("Labels must not be stored in the model-visible population artifact")
    if population["transaction_id"].astype(str).duplicated().any():
        raise ValueError("Frozen population contains duplicate transaction IDs")

    split_ids: dict[str, set[str]] = {}
    for split_name, label_key in [
        ("validation", "validation_labels"),
        ("test", "sealed_test_labels"),
    ]:
        labels_path = Path(manifest["generated_artifacts"][label_key]["path"])
        labels = pd.read_parquet(labels_path)
        expected = set(
            population.loc[population["split"].eq(split_name), "transaction_id"].astype(str)
        )
        actual = set(labels["transaction_id"].astype(str))
        if actual != expected:
            raise ValueError(f"{split_name} labels do not match the frozen population")
        split_ids[split_name] = actual
    if split_ids["validation"] & split_ids["test"]:
        raise ValueError("Validation and test cohorts overlap")

    report = {
        "benchmark_id": manifest["benchmark_id"],
        "verified": True,
        "manifest_sha256": sha256_file(manifest_path),
        "population_rows": len(population),
        "validation_rows": len(split_ids["validation"]),
        "sealed_test_rows": len(split_ids["test"]),
        "test_status": manifest["test_status"],
    }
    report_path = benchmark_dir / "verification_report.json"
    _write_json(report_path, report)
    return report


def score_frozen_benchmark(
    *,
    benchmark_dir: str | Path,
    outputs_by_system: Mapping[str, str | Path | pd.DataFrame],
    split: str,
    unseal_test: bool = False,
) -> dict[str, Any]:
    """Score one or more reviewers against an immutable validation or test cohort."""
    benchmark_dir = Path(benchmark_dir)
    verification = verify_frozen_benchmark(benchmark_dir)
    manifest = _read_json(benchmark_dir / "benchmark_manifest.json")
    spec = load_benchmark_spec(Path(manifest["source_artifacts"]["spec"]["path"]))
    allowed_splits = {
        spec["cohort"]["prompt_selection_split"],
        spec["cohort"]["final_evaluation_split"],
    }
    if split not in allowed_splits:
        raise ValueError(f"split must be one of {sorted(allowed_splits)}")
    if split == spec["cohort"]["final_evaluation_split"] and not unseal_test:
        raise PermissionError(
            "The final test is procedurally sealed. Pass unseal_test=True only after "
            "the prompt, checkpoints, parser, policy, and experiment card are frozen."
        )
    test_access_log = benchmark_dir / "test_access_log.jsonl"
    if split == spec["cohort"]["final_evaluation_split"] and test_access_log.exists():
        raise PermissionError(
            "The final test has already been opened. Use the saved scorecard and "
            "test_access_log.jsonl; changing systems requires a new benchmark version."
        )
    if not outputs_by_system:
        raise ValueError("At least one reviewer output is required")
    declared_systems = {entry["id"]: entry for entry in spec["systems"]}
    required_outputs = {
        system_id
        for system_id, entry in declared_systems.items()
        if entry.get("required") and system_id != "upstream_only"
    }
    supplied_systems = set(outputs_by_system)
    if missing := required_outputs - supplied_systems:
        raise ValueError(f"Required benchmark systems are missing: {sorted(missing)}")
    if unknown := supplied_systems - set(declared_systems):
        raise ValueError(f"Systems are not declared in the benchmark: {sorted(unknown)}")

    population = pd.read_parquet(
        Path(manifest["generated_artifacts"]["population"]["path"])
    )
    population = population.loc[population["split"].eq(split)].copy()
    label_key = "validation_labels" if split == "validation" else "sealed_test_labels"
    labels = pd.read_parquet(
        Path(manifest["generated_artifacts"][label_key]["path"])
    )
    population = population.merge(labels, on="transaction_id", validate="one_to_one")
    population["transaction_id"] = population["transaction_id"].astype(str)

    normalized_outputs: dict[str, pd.DataFrame] = {}
    truth = population.set_index("transaction_id")[["is_fraud", "amount"]]
    output_artifacts: dict[str, dict[str, Any]] = {}
    for system, value in outputs_by_system.items():
        outputs = value.copy() if isinstance(value, pd.DataFrame) else pd.read_parquet(value)
        if isinstance(value, pd.DataFrame):
            output_artifacts[system] = {"in_memory": True, "rows": len(value)}
        else:
            output_artifacts[system] = _artifact_record(Path(value))
        if "transaction_id" not in outputs:
            raise ValueError(f"System {system} output is missing transaction_id")
        outputs = outputs.copy()
        outputs["transaction_id"] = outputs["transaction_id"].astype(str)
        _validate_output_metadata(system, outputs, manifest)
        outputs = outputs.drop(columns=["ground_truth", "amount"], errors="ignore")
        outputs = outputs.merge(
            truth.rename(columns={"is_fraud": "ground_truth"}),
            left_on="transaction_id",
            right_index=True,
            how="left",
            validate="one_to_one",
        )
        normalized_outputs[system] = outputs

    contract = spec["output_contract"]
    report = evaluate_prompt_variants(
        population,
        normalized_outputs,
        block_at_or_above=int(contract["block_at_or_above"]),
        invalid_fallback=str(contract["invalid_output_fallback"]),
    )
    report["benchmark"] = {
        "benchmark_id": manifest["benchmark_id"],
        "manifest_sha256": verification["manifest_sha256"],
        "split": split,
        "test_unsealed": bool(split == "test" and unseal_test),
        "population_rows": len(population),
        "review_rows": int(population["route_action"].eq("review").sum()),
        "system_outputs": output_artifacts,
    }
    report["gate_results"] = _score_gates(spec, report, population)
    report["uncertainty"] = _bootstrap_report(
        spec, population, normalized_outputs
    )
    if split == "test":
        _append_test_access_log(benchmark_dir, manifest, outputs_by_system)
    return report


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_prompt_selection(
    spec: dict[str, Any], selection_report: dict[str, Any], selected_prompt: dict[str, Any]
) -> None:
    required = {
        "selected_prompt",
        "prompt_version",
        "model",
        "cohort_sha256",
        "guidance_sha256",
        "calibration_sha256",
        "post_training_recommendation",
        "block_at_or_above",
    }
    if missing := required - set(selected_prompt):
        raise ValueError(f"Selected prompt manifest is missing fields: {sorted(missing)}")
    decision = selection_report.get("decision", {})
    if decision.get("selected_prompt") != selected_prompt["selected_prompt"]:
        raise ValueError("Prompt selection report and selected manifest disagree")
    report_model = selection_report.get("model", {})
    if report_model != selected_prompt["model"]:
        raise ValueError("Prompt selection report and selected manifest use different models")
    expected_threshold = int(spec["output_contract"]["block_at_or_above"])
    report_threshold = selection_report.get("action_policy", {}).get(
        "block_at_or_above"
    )
    if int(selected_prompt["block_at_or_above"]) != expected_threshold:
        raise ValueError("Selected prompt action threshold differs from benchmark spec")
    if report_threshold is None or int(report_threshold) != expected_threshold:
        raise ValueError("Prompt selection report action threshold differs from benchmark spec")
    if selected_prompt.get("selection_splits") != [
        spec["cohort"]["prompt_selection_split"]
    ]:
        raise ValueError("Prompt selection must be documented as validation-only")
    revision = selected_prompt["model"].get("revision")
    rejected = spec["freeze_requirements"].get("reject_model_revision_values", [])
    if spec["freeze_requirements"].get("require_pinned_model_revision") and revision in rejected:
        raise ValueError("Freeze requires an immutable model revision, not main/latest/blank")


def _validate_prediction_population(spec: dict[str, Any], predictions: pd.DataFrame) -> None:
    if predictions["transaction_id"].duplicated().any():
        raise ValueError("Review predictions contain duplicate transaction IDs")
    allowed_actions = set(spec["cohort"]["allowed_route_actions"])
    observed_actions = set(predictions["route_action"].dropna().astype(str))
    if not observed_actions <= allowed_actions:
        raise ValueError(f"Unexpected route actions: {sorted(observed_actions - allowed_actions)}")
    expected_splits = set(spec["cohort"]["source_splits"])
    if not expected_splits <= set(predictions["split"].astype(str)):
        raise ValueError("Predictions do not contain both validation and test")
    if not np.isfinite(predictions["amount"].astype(float)).all():
        raise ValueError("amount contains non-finite values")
    if (predictions["amount"].astype(float) < 0).any():
        raise ValueError("amount must be non-negative")


def _validate_output_metadata(
    system: str, outputs: pd.DataFrame, manifest: dict[str, Any]
) -> None:
    required = {"response", "latency_s", "prompt_tokens", "prompt_version", "model", "revision"}
    if missing := required - set(outputs):
        raise ValueError(f"System {system} output is missing metadata: {sorted(missing)}")
    prompt_versions = set(outputs["prompt_version"].dropna().astype(str))
    if prompt_versions != {str(manifest["prompt"]["prompt_version"])}:
        raise ValueError(f"System {system} did not use the frozen prompt version")
    if system == "qwen_base_selected_prompt":
        expected_model = manifest["prompt"]["model"]
        if set(outputs["model"].dropna().astype(str)) != {str(expected_model["id"])}:
            raise ValueError("Base reviewer output did not use the frozen model ID")
        if set(outputs["revision"].dropna().astype(str)) != {
            str(expected_model["revision"])
        }:
            raise ValueError("Base reviewer output did not use the frozen model revision")


def _validate_against_canonical(
    spec: dict[str, Any], canonical_path: Path, predictions: pd.DataFrame
) -> pd.DataFrame:
    canonical = pd.read_parquet(
        canonical_path, columns=["transaction_id", "event_time", "is_fraud"]
    )
    if len(canonical) != int(spec["dataset"]["expected_rows"]):
        raise ValueError(
            f"Canonical row count is {len(canonical)}, expected {spec['dataset']['expected_rows']}"
        )
    if int(canonical["is_fraud"].sum()) != int(spec["dataset"]["expected_fraud_rows"]):
        raise ValueError("Canonical fraud row count does not match the dataset contract")
    canonical["transaction_id"] = canonical["transaction_id"].astype(str)
    if canonical["transaction_id"].duplicated().any():
        raise ValueError("Canonical data contains duplicate transaction IDs")
    canonical["event_time"] = pd.to_datetime(canonical["event_time"], utc=True)
    observed_start = canonical["event_time"].min().date().isoformat()
    observed_end = canonical["event_time"].max().date().isoformat()
    if observed_start != str(spec["dataset"]["expected_start"]):
        raise ValueError(f"Canonical start date is {observed_start}, expected {spec['dataset']['expected_start']}")
    if observed_end != str(spec["dataset"]["expected_end"]):
        raise ValueError(f"Canonical end date is {observed_end}, expected {spec['dataset']['expected_end']}")
    lookup = canonical.set_index("transaction_id")[["event_time", "is_fraud"]]
    checked = predictions.merge(
        lookup,
        left_on="transaction_id",
        right_index=True,
        how="left",
        suffixes=("", "_canonical"),
        validate="one_to_one",
    )
    if checked["event_time_canonical"].isna().any():
        raise ValueError("Predictions contain transaction IDs absent from canonical data")
    if not checked["event_time"].eq(checked["event_time_canonical"]).all():
        raise ValueError("Prediction event times differ from canonical data")
    if not checked["is_fraud"].isin([0, 1]).all():
        raise ValueError("Canonical outcome labels must be binary")
    return checked.drop(columns=["event_time_canonical"])


def _validate_frozen_cohorts(
    spec: dict[str, Any],
    population: pd.DataFrame,
    split_manifest: dict[str, Any],
    selection_report: dict[str, Any],
    selected_prompt: dict[str, Any],
) -> None:
    for split_name in spec["cohort"]["source_splits"]:
        frame = population.loc[population["split"].eq(split_name)]
        declared = split_manifest.get(split_name)
        if declared is None:
            raise ValueError(f"Split manifest is missing {split_name}")
        if not isinstance(declared, dict):
            raise TypeError(f"Split manifest entry {split_name} must be an object")
        if int(declared.get("rows", -1)) != len(frame):
            raise ValueError(f"Split-manifest row count does not match {split_name}")

    validation_name = spec["cohort"]["prompt_selection_split"]
    test_name = spec["cohort"]["final_evaluation_split"]
    validation = population.loc[population["split"].eq(validation_name)]
    test = population.loc[population["split"].eq(test_name)]
    if validation["event_time"].max() >= test["event_time"].min():
        raise ValueError("Validation must end before test begins")

    review_ids = validation.loc[
        validation["route_action"].eq("review"), "transaction_id"
    ].astype(str).tolist()
    observed_hash = cohort_sha256(review_ids)
    if selected_prompt["cohort_sha256"] != observed_hash:
        raise ValueError("Selected prompt cohort does not match frozen validation review IDs")
    report_count = selection_report.get("review_transaction_count")
    if report_count is not None and int(report_count) != len(review_ids):
        raise ValueError("Prompt selection report has a different review cohort size")


def _split_summary(
    population: pd.DataFrame, split: str, *, expose_labels: bool
) -> dict[str, Any]:
    frame = population.loc[population["split"].eq(split)].copy()
    review_ids = frame.loc[frame["route_action"].eq("review"), "transaction_id"].astype(str)
    summary: dict[str, Any] = {
        "rows": len(frame),
        "start": frame["event_time"].min().isoformat(),
        "end": frame["event_time"].max().isoformat(),
        "review_rows": len(review_ids),
        "review_rate": float(len(review_ids) / len(frame)),
        "population_cohort_sha256": cohort_sha256(frame["transaction_id"].astype(str).tolist()),
        "review_cohort_sha256": cohort_sha256(review_ids.tolist()),
        "labels_exposed_in_manifest": expose_labels,
    }
    if expose_labels:
        summary.update(
            {
                "fraud_rows": int(frame["is_fraud"].sum()),
                "fraud_prevalence": float(frame["is_fraud"].mean()),
            }
        )
    return summary


def _score_gates(
    spec: dict[str, Any], report: dict[str, Any], population: pd.DataFrame
) -> dict[str, Any]:
    guardrails = spec["guardrails"]
    primary = spec["metrics"]["primary"][0]
    secondary = spec["metrics"]["secondary"][0]
    upstream = report["upstream_only"]
    review_rate = float(population["route_action"].eq("review").mean())
    results: dict[str, Any] = {}
    for system, values in report["variants"].items():
        serving = values["serving"]
        reviewer = values["reviewer"]
        metrics = values["population"]
        checks = {
            "primary_lift": (
                metrics[primary["id"]] - upstream[primary["id"]]
                >= float(primary["minimum_absolute_lift_over_upstream"])
            ),
            "secondary_lift": (
                metrics[secondary["id"]] - upstream[secondary["id"]]
                >= float(secondary["minimum_absolute_lift_over_upstream"])
            ),
            "legitimate_value_decline": (
                metrics["legitimate_value_decline_rate"]
                <= float(guardrails["maximum_legitimate_value_decline_rate"])
            ),
            "review_rate": review_rate <= float(guardrails["maximum_review_rate"]),
            "parse_success": (
                reviewer["parse_success_rate"]
                >= float(guardrails["minimum_parse_success_rate"])
            ),
            "mean_prompt_tokens": (
                serving["mean_prompt_tokens"]
                <= float(guardrails["maximum_mean_prompt_tokens"])
            ),
        }
        max_latency = guardrails.get("maximum_p95_latency_s")
        if max_latency is not None:
            checks["p95_latency"] = serving["p95_latency_s"] <= float(max_latency)
        results[system] = {
            "passed": bool(all(checks.values())),
            "checks": checks,
            "primary_absolute_lift": float(
                metrics[primary["id"]] - upstream[primary["id"]]
            ),
            "secondary_absolute_lift": float(
                metrics[secondary["id"]] - upstream[secondary["id"]]
            ),
        }
    return results


def _bootstrap_report(
    spec: dict[str, Any], population: pd.DataFrame, outputs: Mapping[str, pd.DataFrame]
) -> dict[str, Any]:
    contract = spec["output_contract"]
    decision_frame = population.copy()
    decision_frame["decision__upstream_only"] = decision_frame["route_action"].eq("block")
    decision_columns = {"upstream_only": "decision__upstream_only"}
    for system, output in outputs.items():
        reviewed = attach_llm_decisions(
            output,
            block_at_or_above=int(contract["block_at_or_above"]),
            invalid_fallback=str(contract["invalid_output_fallback"]),
        )
        composed = combine_policy_decisions(decision_frame, reviewed)
        column = f"decision__{system}"
        decision_frame[column] = composed["final_block"].to_numpy()
        decision_columns[system] = column

    uncertainty = spec["uncertainty"]
    samples = paired_group_bootstrap(
        decision_frame,
        decision_columns=decision_columns,
        group_column=str(uncertainty["group_column"]),
        n_replicates=int(uncertainty["replicates"]),
        seed=int(uncertainty["seed"]),
    )
    summary = summarize_bootstrap(samples)
    primary_id = spec["metrics"]["primary"][0]["id"]
    deltas: dict[str, dict[str, float]] = {}
    primary_samples = samples.pivot(
        index="replicate", columns="system", values=primary_id
    )
    for system in outputs:
        delta = primary_samples[system] - primary_samples["upstream_only"]
        deltas[system] = {
            "median": float(delta.median()),
            "lower_95": float(delta.quantile(0.025)),
            "upper_95": float(delta.quantile(0.975)),
        }
    return {
        "method": uncertainty["method"],
        "group_column": uncertainty["group_column"],
        "replicates": int(uncertainty["replicates"]),
        "absolute_intervals": summary.to_dict(orient="records"),
        f"{primary_id}_delta_vs_upstream": deltas,
    }


def _append_test_access_log(
    benchmark_dir: Path,
    manifest: dict[str, Any],
    outputs: Mapping[str, str | Path | pd.DataFrame],
) -> None:
    record = {
        "opened_at_utc": datetime.now(UTC).isoformat(),
        "benchmark_manifest_sha256": sha256_file(benchmark_dir / "benchmark_manifest.json"),
        "systems": {
            name: (
                {"in_memory": True}
                if isinstance(value, pd.DataFrame)
                else {"path": str(value), "sha256": sha256_file(value)}
            )
            for name, value in outputs.items()
        },
        "test_cohort_sha256": manifest["cohorts"]["test"]["population_cohort_sha256"],
    }
    with (benchmark_dir / "test_access_log.jsonl").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def _artifact_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
