from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fraud_detection.baf.data import baf_report, canonicalize_baf
from fraud_detection.baf.diagnostics import (
    build_baf_semantic_profile,
    render_baf_diagnostic_prompts,
    render_baf_semantic_review_prompts,
    semantic_profile_sha256,
)
from fraud_detection.baf.evaluation import evaluate_baf_reviewer
from fraud_detection.baf.prompt import (
    BafApplicationPromptBuilder,
    render_baf_review_prompts,
)
from fraud_detection.baf.upstream import train_baf_upstream
from fraud_detection.config import load_config
from fraud_detection.data.adapters import (
    CANONICAL_COLUMNS,
    canonicalization_report,
    canonicalize_fraud_handbook,
    canonicalize_ieee_cis,
    canonicalize_paysim,
)
from fraud_detection.data.synthetic import SimulationConfig, simulate_transactions
from fraud_detection.evaluation.benchmark import (
    freeze_benchmark,
    score_frozen_benchmark,
    verify_frozen_benchmark,
)
from fraud_detection.evaluation.metrics import (
    evaluate_scores,
    select_f1_threshold,
    select_operating_threshold,
)
from fraud_detection.features.temporal import build_temporal_features, chronological_split
from fraud_detection.models.traditional import (
    DERIVED_NUMERIC_FEATURES,
    SUPPORTED_MODEL_CANDIDATES,
    FeatureColumns,
    add_point_in_time_features,
    build_baseline_pipeline,
    fit_platt_calibrator,
    predict_fraud_probability,
    resolve_feature_columns,
)
from fraud_detection.prompts.calibration import build_matured_calibration_examples
from fraud_detection.prompts.render import iter_review_prompts, render_review_prompts
from fraud_detection.prompts.variants import cohort_sha256, load_prompt_variants
from fraud_detection.routing.policy import (
    quantile_threshold_candidates,
    select_router_policy,
)
from fraud_detection.serving.prompt import FraudPromptBuilder, PromptComponents
from fraud_detection.upstream.bundle import (
    freeze_upstream_bundle,
    install_upstream_bundle,
    verify_upstream_bundle,
)

PREDICTION_CONTEXT_COLUMNS = [
    "transaction_id",
    "event_time",
    "customer_id",
    "amount",
    "is_fraud",
    "customer_prior_count_1h",
    "customer_prior_count_24h",
    "customer_prior_amount_mean_24h",
    "customer_seconds_since_previous",
]


def _json_default(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def command_simulate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    values = config["simulation"]
    simulation = SimulationConfig(
        n_transactions=int(values["n_transactions"]),
        n_customers=int(values["n_customers"]),
        n_terminals=int(values["n_terminals"]),
        n_days=int(values["n_days"]),
        seed=int(config["seed"]),
    )
    frame = simulate_transactions(simulation)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    summary = {
        "output": str(output),
        "rows": len(frame),
        "customers": int(frame["customer_id"].nunique()),
        "fraud_count": int(frame["is_fraud"].sum()),
        "fraud_prevalence": float(frame["is_fraud"].mean()),
        "start": frame["event_time"].min(),
        "end": frame["event_time"].max(),
    }
    print(json.dumps(summary, indent=2, default=_json_default))


def command_canonicalize(args: argparse.Namespace) -> None:
    source_path = Path(args.input)
    if source_path.suffix.lower() in {".parquet", ".pq"}:
        source = pd.read_parquet(source_path)
    else:
        source = pd.read_csv(source_path)
    if args.source == "fraud-handbook":
        canonical = canonicalize_fraud_handbook(source, label_delay_days=args.label_delay_days)
    elif args.source == "paysim":
        if not args.timeline_origin:
            raise ValueError("--timeline-origin with timezone is required for PaySim")
        canonical = canonicalize_paysim(
            source,
            timeline_origin=args.timeline_origin,
            label_delay_days=args.label_delay_days,
        )
    else:
        if not args.timeline_origin:
            raise ValueError("--timeline-origin with timezone is required for IEEE-CIS")
        canonical = canonicalize_ieee_cis(
            source,
            timeline_origin=args.timeline_origin,
            label_delay_days=args.label_delay_days,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_parquet(output, index=False)
    report = canonicalization_report(canonical, label_delay_days=args.label_delay_days)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(report.__dict__, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), **report.__dict__}, indent=2))


def command_canonicalize_baf(args: argparse.Namespace) -> None:
    source_path = Path(args.input)
    source = (
        pd.read_parquet(source_path)
        if source_path.suffix.lower() in {".parquet", ".pq"}
        else pd.read_csv(source_path)
    )
    canonical = canonicalize_baf(source)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_parquet(output, index=False)
    report = baf_report(canonical)
    manifest = {
        **asdict(report),
        "source": str(source_path),
        "source_sha256": _sha256(source_path),
        "canonical_sha256": _sha256(output),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "manifest": str(manifest_path), **manifest}, indent=2))


def command_train_baf_upstream(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    applications = pd.read_parquet(args.data)
    result = train_baf_upstream(
        applications,
        model_config=config["upstream"],
        router_config=config["router"],
    )
    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    model_path = artifacts / "model.joblib"
    joblib.dump(result.model, model_path)
    prediction_columns = [
        "application_id",
        "application_month",
        "upstream_score",
        "split",
        "route_action",
        "upstream_only_block",
    ]
    predictions_path = artifacts / "review_predictions.parquet"
    result.predictions[prediction_columns].to_parquet(predictions_path, index=False)
    (artifacts / "router_policy.json").write_text(
        json.dumps(
            {
                "training": result.train_router.to_dict(),
                "evaluation": result.evaluation_router.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report = {
        **result.report,
        "model_sha256": _sha256(model_path),
        "predictions_sha256": _sha256(predictions_path),
    }
    (artifacts / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"artifacts_dir": str(artifacts), **report}, indent=2))


def command_build_baf_prompts(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    applications = pd.read_parquet(args.data)
    predictions = pd.read_parquet(args.predictions)
    if args.balance_ground_truth:
        if set(args.splits) != {"train_oof"}:
            raise ValueError("--balance-ground-truth requires --splits train_oof")
        eligible = predictions.loc[
            predictions["split"].eq("train_oof") & predictions["route_action"].eq("review"),
            ["application_id"],
        ].merge(
            applications[["application_id", "is_fraud"]],
            on="application_id",
            how="left",
            validate="one_to_one",
        )
        if eligible["is_fraud"].isna().any():
            raise ValueError("Some train_oof review rows are missing canonical labels")
        per_class = int(eligible["is_fraud"].value_counts().min())
        sampled = pd.concat(
            [
                group.sample(per_class, random_state=2026)
                for _, group in eligible.groupby("is_fraud")
            ],
            ignore_index=True,
        ).sample(frac=1, random_state=2026)
        selected_ids = set(sampled["application_id"])
        predictions = predictions.loc[predictions["application_id"].isin(selected_ids)].copy()
    builder = BafApplicationPromptBuilder(
        prompt_version=str(config["prompt"]["version"]),
        target_input_tokens=int(config["prompt"]["target_input_tokens"]),
    )
    records = render_baf_review_prompts(
        applications,
        predictions,
        prompt_builder=builder,
        splits=args.splits,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    manifest = {
        "output": str(output),
        "rows": len(records),
        "splits": list(args.splits),
        "prompt_version": builder.prompt_version,
        "template_sha256": builder.template_sha256,
        "schema_sha256": builder.schema_sha256,
        "file_sha256": _sha256(output),
        "cohort_sha256": hashlib.sha256(
            "\n".join(record["application_id"] for record in records).encode("utf-8")
        ).hexdigest(),
        "balanced_ground_truth": bool(args.balance_ground_truth),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **manifest}, indent=2))


def command_build_baf_semantic_profile(args: argparse.Namespace) -> None:
    applications = pd.read_parquet(args.data)
    predictions = pd.read_parquet(args.predictions)
    profile = build_baf_semantic_profile(
        applications,
        predictions,
        split=args.split,
        prior_strength=float(args.prior_strength),
        quantile_bins=int(args.quantile_bins),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "rows": profile["rows"],
                "base_fraud_rate": profile["base_fraud_rate"],
                "profile_sha256": profile["profile_sha256"],
            },
            indent=2,
        )
    )


def command_build_baf_diagnostic_prompts(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    applications = pd.read_parquet(args.data)
    predictions = pd.read_parquet(args.predictions)
    profile_path = Path(args.profile)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if profile.get("profile_sha256") != semantic_profile_sha256(profile):
        raise ValueError("Semantic profile hash does not match its contents")
    sample_size = int(args.score_quantiles) * 2 * int(args.per_label_per_quantile)
    if args.sample_size is not None and int(args.sample_size) != sample_size:
        raise ValueError(
            "--sample-size must equal score_quantiles * 2 labels * per_label_per_quantile"
        )
    records = render_baf_diagnostic_prompts(
        applications,
        predictions,
        profile,
        split=args.split,
        score_quantiles=int(args.score_quantiles),
        per_label_per_quantile=int(args.per_label_per_quantile),
        random_state=int(args.seed),
        target_input_tokens=int(config["prompt"]["target_input_tokens"]),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    manifest = {
        "output": str(output),
        "rows": len(records),
        "split": args.split,
        "labels": pd.Series([record["ground_truth"] for record in records])
        .value_counts()
        .sort_index()
        .to_dict(),
        "score_quantiles": int(args.score_quantiles),
        "per_label_per_quantile": int(args.per_label_per_quantile),
        "seed": int(args.seed),
        "profile_sha256": profile["profile_sha256"],
        "prompt_version": records[0]["prompt_version"],
        "estimated_prompt_tokens": {
            "min": min(record["approximate_tokens"] for record in records),
            "max": max(record["approximate_tokens"] for record in records),
        },
        "prompt_sha256": _sha256(output),
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **manifest}, indent=2))


def command_build_baf_semantic_prompts(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    applications = pd.read_parquet(args.data)
    predictions = pd.read_parquet(args.predictions)
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    approval = json.loads(Path(args.approval_manifest).read_text(encoding="utf-8"))
    if approval.get("approved") is not True:
        raise ValueError("Semantic full-cohort prompt requires explicit manual approval")
    if approval.get("approved_prompt_version") != "baf-application-review-v2":
        raise ValueError("Approval manifest does not select baf-application-review-v2")
    if approval.get("profile_sha256") != profile.get("profile_sha256"):
        raise ValueError("Approval manifest and semantic profile hashes do not match")
    records = render_baf_semantic_review_prompts(
        applications,
        predictions,
        profile,
        split=args.split,
        target_input_tokens=int(config["prompt"]["target_input_tokens"]),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    manifest = {
        "output": str(output),
        "rows": len(records),
        "split": args.split,
        "profile_sha256": profile["profile_sha256"],
        "prompt_sha256": _sha256(output),
        "approved_full_run": True,
    }
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **manifest}, indent=2))


def command_score_baf_reviewers(args: argparse.Namespace) -> None:
    applications = pd.read_parquet(args.data, columns=["application_id", "is_fraud"])
    predictions = pd.read_parquet(args.predictions)
    population = predictions.merge(
        applications,
        on="application_id",
        how="left",
        validate="one_to_one",
    )
    population = population.loc[population["split"].eq(args.split)].copy()
    if population["is_fraud"].isna().any():
        raise ValueError("BAF score population is missing labels")
    reports: dict[str, Any] = {}
    for value in args.system:
        if "=" not in value:
            raise ValueError("Each --system must use NAME=/path/to/outputs.parquet")
        name, raw_path = value.split("=", 1)
        if not name or name in reports:
            raise ValueError(f"Invalid or duplicate --system value: {value}")
        outputs = pd.read_parquet(raw_path)
        if "split" in outputs.columns:
            outputs = outputs.loc[outputs["split"].eq(args.split)].copy()
        reports[name] = evaluate_baf_reviewer(
            population,
            outputs,
            block_at_or_above=int(args.block_at_or_above),
            invalid_fallback=args.invalid_fallback,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "systems": list(reports)}, indent=2))


def _split_manifest(split: Any) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    for name in ["train", "first_embargo", "validation", "second_embargo", "test"]:
        frame = getattr(split, name)
        summary = {
            "rows": len(frame),
            "start": frame["event_time"].min(),
            "end": frame["event_time"].max(),
        }
        if name != "test":
            summary["fraud_count"] = int(frame["is_fraud"].sum())
            summary["fraud_prevalence"] = float(frame["is_fraud"].mean())
        manifest[name] = summary
    return manifest


def _make_model(
    model_config: dict[str, Any],
    candidate_name: str,
    feature_columns: FeatureColumns,
):
    return build_baseline_pipeline(
        candidate_name=candidate_name,
        random_state=int(model_config["random_state"]),
        max_iter=int(model_config["max_iter"]),
        learning_rate=float(model_config["learning_rate"]),
        max_leaf_nodes=int(model_config["max_leaf_nodes"]),
        l2_regularization=float(model_config["l2_regularization"]),
        random_forest_n_estimators=int(model_config.get("random_forest_n_estimators", 160)),
        random_forest_max_depth=int(model_config.get("random_forest_max_depth", 18)),
        random_forest_min_samples_leaf=int(model_config.get("random_forest_min_samples_leaf", 20)),
        random_forest_n_jobs=int(model_config.get("random_forest_n_jobs", 1)),
        features=feature_columns,
    )


def _fit_temporally_calibrated_model(
    frame: pd.DataFrame,
    model_config: dict[str, Any],
    candidate_name: str,
    feature_columns: FeatureColumns,
):
    ordered = frame
    if not frame["event_time"].is_monotonic_increasing:
        ordered = frame.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)
    fraction = float(model_config.get("calibration_fraction", 0.15))
    cut = min(len(ordered) - 1, max(1, int(len(ordered) * (1.0 - fraction))))
    fit_frame = ordered.iloc[:cut]
    calibration_frame = ordered.iloc[cut:]
    if fit_frame["is_fraud"].nunique() != 2:
        raise ValueError("Model-fit window must contain both classes")
    model = _make_model(model_config, candidate_name, feature_columns)
    fit_kwargs = {}
    if candidate_name.startswith("lightgbm"):
        fit_kwargs["classifier__categorical_feature"] = list(
            range(len(feature_columns.numeric), len(feature_columns.all))
        )
    model.fit(fit_frame[feature_columns.all], fit_frame["is_fraud"], **fit_kwargs)
    return fit_platt_calibrator(
        model,
        calibration_frame,
        features=feature_columns,
    )


def _expanding_oof_scores(
    train: pd.DataFrame,
    model_config: dict[str, Any],
    candidate_name: str,
    feature_columns: FeatureColumns,
    n_chunks: int = 4,
) -> pd.DataFrame:
    """Score later training chunks using models fitted only on earlier matured rows."""
    boundaries = np.linspace(0, len(train), n_chunks + 1).round().astype(int)
    scored: list[pd.DataFrame] = []
    for index in range(1, n_chunks):
        prediction_chunk = train.iloc[boundaries[index] : boundaries[index + 1]]
        print(
            f"      OOF fold {index}/{n_chunks - 1}: "
            f"fit through row {boundaries[index]:,}, "
            f"score {len(prediction_chunk):,} rows",
            flush=True,
        )
        cutoff = prediction_chunk["event_time"].min()
        fit_frame = train.iloc[: boundaries[index]]
        if "label_available_time" in fit_frame.columns:
            label_time = pd.to_datetime(fit_frame["label_available_time"], utc=True)
            fit_frame = fit_frame.loc[label_time <= cutoff]
        if len(fit_frame) < 100 or fit_frame["is_fraud"].nunique() < 2:
            continue
        try:
            fold_model = _fit_temporally_calibrated_model(
                fit_frame,
                model_config,
                candidate_name,
                feature_columns,
            )
        except ValueError:
            # Early folds can be too small for a separate calibration window. Skip them rather
            # than mixing future rows or emitting scores on an incompatible scale.
            continue
        scores = predict_fraud_probability(fold_model, prediction_chunk)
        scored_chunk = prediction_chunk[PREDICTION_CONTEXT_COLUMNS].copy()
        scored_chunk["upstream_score"] = scores
        scored_chunk["split"] = "train_oof"
        scored.append(scored_chunk)
        del fold_model, scores
        gc.collect()
    if not scored:
        raise RuntimeError("Unable to generate out-of-fold scores; increase the training data size")
    return pd.concat(scored, ignore_index=True)


def _select_threshold(
    model_config: dict[str, Any],
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
) -> float:
    if model_config.get("threshold_objective") == "f1":
        return select_f1_threshold(labels, scores)
    return select_operating_threshold(
        labels,
        scores,
        amounts,
        max_legitimate_value_decline_rate=float(
            model_config["maximum_legitimate_value_decline_rate"]
        ),
        min_precision=float(model_config["minimum_precision"]),
    )


def _routing_diagnostics(frame: pd.DataFrame) -> dict[str, Any]:
    actions = frame["route_action"].astype(str)
    labels = frame["is_fraud"].astype(int)
    legitimate = labels.eq(0)
    fraud = labels.eq(1)
    reviewed = actions.eq("review")
    blocked = actions.eq("block")
    allowed = actions.eq("allow")
    legitimate_rows = int(legitimate.sum())
    fraud_rows = int(fraud.sum())
    reviewed_rows = int(reviewed.sum())
    fraud_review_rows = int((reviewed & fraud).sum())
    fraud_block_rows = int((blocked & fraud).sum())
    return {
        "rows": len(frame),
        "route_counts": actions.value_counts().to_dict(),
        "review_rate": float(reviewed.mean()),
        "upstream_block_rate": float(blocked.mean()),
        "legitimate_review_rows": int((reviewed & legitimate).sum()),
        "legitimate_review_rate": (
            float((reviewed & legitimate).sum() / legitimate_rows)
            if legitimate_rows
            else float("nan")
        ),
        "fraud_review_rows": fraud_review_rows,
        "fraud_block_rows": fraud_block_rows,
        "fraud_count_coverage": (
            float((fraud_review_rows + fraud_block_rows) / fraud_rows)
            if fraud_rows
            else float("nan")
        ),
        "review_fraud_prevalence": (
            float(fraud_review_rows / reviewed_rows) if reviewed_rows else float("nan")
        ),
        "legitimate_block_rows": int((blocked & legitimate).sum()),
        "fraud_allowed_rows": int((allowed & fraud).sum()),
    }


def command_train_baseline(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    print("[1/7] Loading canonical Parquet", flush=True)
    raw = pd.read_parquet(args.data)
    print(f"Loaded {len(raw):,} rows and {len(raw.columns):,} columns", flush=True)
    feature_config = config["features"]
    print("[2/7] Building strict-prior temporal features", flush=True)
    features = build_temporal_features(
        raw,
        customer_windows_hours=feature_config["customer_windows_hours"],
        terminal_windows_hours=feature_config["terminal_windows_hours"],
    )
    del raw
    gc.collect()
    features = add_point_in_time_features(features)
    split = chronological_split(features, **config["split"])
    manifest = _split_manifest(split)
    del features
    gc.collect()

    validation_start = split.validation["event_time"].min()
    train = split.train
    if "label_available_time" in train.columns:
        label_time = pd.to_datetime(train["label_available_time"], utc=True)
        train = train.loc[label_time <= validation_start]

    model_config = config["model"]
    print("[3/7] Screening source-native features on matured training rows", flush=True)
    feature_columns = resolve_feature_columns(
        train,
        labels=train["is_fraud"],
        max_source_numeric_features=int(model_config.get("max_source_numeric_features", 256)),
    )
    enriched_feature_columns = FeatureColumns(
        numeric=(*feature_columns.numeric, *DERIVED_NUMERIC_FEATURES),
        categorical=feature_columns.categorical,
    )
    print(
        f"Selected {len(feature_columns.numeric):,} numeric and "
        f"{len(feature_columns.categorical):,} categorical features",
        flush=True,
    )
    compact_columns = list(
        dict.fromkeys(
            [
                *enriched_feature_columns.all,
                *PREDICTION_CONTEXT_COLUMNS,
                "label_available_time",
            ]
        )
    )
    oof_train = split.train[compact_columns].copy()
    validation_frame = split.validation[compact_columns].copy()
    test_frame = split.test[compact_columns].copy()
    del split, train
    gc.collect()
    matured_labels = pd.to_datetime(oof_train["label_available_time"], utc=True)
    train = oof_train.loc[matured_labels <= validation_start]

    candidate_names = list(model_config.get("candidates", ["hist_gradient_boosting"]))
    if not candidate_names or len(candidate_names) != len(set(candidate_names)):
        raise ValueError("model.candidates must be a non-empty list of unique names")
    unknown_candidates = set(candidate_names) - set(SUPPORTED_MODEL_CANDIDATES)
    if unknown_candidates:
        raise ValueError(f"Unsupported model candidates: {sorted(unknown_candidates)}")
    selection_metric = str(model_config.get("selection_metric", "average_precision"))
    router_config = config["router"]
    validation_labels = validation_frame["is_fraud"].to_numpy()
    validation_amounts = validation_frame["amount"].to_numpy()
    candidate_scores: dict[str, np.ndarray] = {}
    candidate_thresholds: dict[str, float] = {}
    candidate_metrics: dict[str, dict[str, Any]] = {}
    candidate_routing: dict[str, dict[str, Any]] = {}
    best_candidate: tuple[tuple[float, ...], str, Any, Any] | None = None
    validation_midpoint = validation_frame["event_time"].median()
    review_periods = pd.Series(
        np.where(
            validation_frame["event_time"].le(validation_midpoint),
            "earlier_validation",
            "later_validation",
        ),
        index=validation_frame.index,
    )
    for candidate_name in candidate_names:
        print(f"[4/7] Fitting candidate: {candidate_name}", flush=True)
        candidate_features = (
            enriched_feature_columns if candidate_name == "lightgbm_enriched" else feature_columns
        )
        candidate_model = _fit_temporally_calibrated_model(
            train, model_config, candidate_name, candidate_features
        )
        scores = predict_fraud_probability(candidate_model, validation_frame)
        candidate_threshold = _select_threshold(
            model_config, validation_labels, scores, validation_amounts
        )
        candidate_scores[candidate_name] = scores
        candidate_thresholds[candidate_name] = candidate_threshold
        candidate_metrics[candidate_name] = evaluate_scores(
            validation_labels, scores, validation_amounts, candidate_threshold
        )
        if selection_metric not in candidate_metrics[candidate_name]:
            raise ValueError(f"Unknown model selection metric: {selection_metric}")
        validation_candidate = validation_frame[
            ["is_fraud", "amount", "customer_prior_count_1h"]
        ].copy()
        validation_candidate["upstream_score"] = scores
        block_candidates = quantile_threshold_candidates(
            scores,
            [float(value) for value in router_config["block_score_quantiles"]],
        )
        review_candidates = quantile_threshold_candidates(
            scores,
            [float(value) for value in router_config["review_score_quantiles"]],
        )
        try:
            candidate_router = select_router_policy(
                validation_candidate,
                block_threshold_candidates=block_candidates,
                review_lower_candidates=review_candidates,
                max_review_rate=float(router_config["max_review_rate"]),
                review_periods=review_periods,
                max_legitimate_value_block_rate=float(
                    router_config["max_legitimate_value_block_rate"]
                ),
                minimum_fraud_count_coverage=float(router_config["minimum_fraud_count_coverage"]),
                minimum_block_precision=float(router_config["minimum_block_precision"]),
                burst_count_1h=int(router_config["burst_count_1h"]),
                high_amount=float(router_config["high_amount"]),
            )
        except ValueError as exc:
            candidate_routing[candidate_name] = {
                "feasible": False,
                "reason": str(exc),
                "block_threshold_candidates": block_candidates,
                "review_lower_candidates": review_candidates,
            }
            del candidate_model, validation_candidate
            gc.collect()
            continue
        candidate_routing[candidate_name] = {
            "feasible": True,
            "feature_count": len(candidate_features.all),
            "policy": asdict(candidate_router.policy),
            "review_rate": candidate_router.review_rate,
            "upstream_block_rate": candidate_router.upstream_block_rate,
            "fraud_value_coverage": (candidate_router.fraud_value_covered_by_block_or_review),
            "fraud_count_coverage": (candidate_router.fraud_count_covered_by_block_or_review),
            "fraud_allowed_rows": int(
                (
                    candidate_router.policy.apply(validation_candidate).eq("allow")
                    & validation_candidate["is_fraud"].eq(1)
                ).sum()
            ),
            "legitimate_value_block_rate": (candidate_router.legitimate_value_block_rate),
            "block_precision": candidate_router.block_precision,
            "block_threshold_candidates": block_candidates,
            "review_lower_candidates": review_candidates,
        }
        candidate_actions = candidate_router.policy.apply(validation_candidate)
        period_coverages = []
        for period_name, period_mask in (
            ("earlier_validation", validation_frame["event_time"].le(validation_midpoint)),
            ("later_validation", validation_frame["event_time"].gt(validation_midpoint)),
        ):
            period_fraud = validation_candidate["is_fraud"].eq(1) & period_mask
            period_allowed = candidate_actions.eq("allow") & period_fraud
            fraud_count = int(period_fraud.sum())
            period_coverage = 1.0 - int(period_allowed.sum()) / fraud_count if fraud_count else 0.0
            period_coverages.append(period_coverage)
            candidate_routing[candidate_name][period_name] = {
                "fraud_count_coverage": period_coverage,
                "fraud_allowed_rows": int(period_allowed.sum()),
                "review_rate": float(candidate_actions.loc[period_mask].eq("review").mean()),
            }
        candidate_routing[candidate_name]["worst_period_fraud_coverage"] = min(period_coverages)
        objective = (
            candidate_router.fraud_count_covered_by_block_or_review,
            min(period_coverages),
            candidate_router.fraud_value_covered_by_block_or_review,
            float(candidate_metrics[candidate_name][selection_metric]),
            -float(candidate_metrics[candidate_name]["brier_score"]),
        )
        if best_candidate is None or objective > best_candidate[0]:
            previous_model = best_candidate[2] if best_candidate is not None else None
            best_candidate = (
                objective,
                candidate_name,
                candidate_model,
                candidate_router,
            )
            del previous_model
        del candidate_model, validation_candidate
        gc.collect()
    if best_candidate is None:
        raise RuntimeError(
            "No model/router pair satisfies the declared validation gates: "
            + json.dumps(candidate_routing, indent=2)
        )
    _, selected_model, model, selection = best_candidate
    selected_feature_columns = (
        enriched_feature_columns if selected_model == "lightgbm_enriched" else feature_columns
    )
    del best_candidate
    validation_scores = candidate_scores[selected_model]
    threshold = candidate_thresholds[selected_model]
    validation_metrics = candidate_metrics[selected_model]
    print(f"[5/7] Generating expanding-window OOF scores for {selected_model}", flush=True)
    oof_predictions = _expanding_oof_scores(
        oof_train, model_config, selected_model, selected_feature_columns
    )
    print("[6/7] Scoring held-out validation and sealed test rows", flush=True)
    test_scores = predict_fraud_probability(model, test_frame)

    validation_predictions = validation_frame[PREDICTION_CONTEXT_COLUMNS].copy()
    validation_predictions["upstream_score"] = validation_scores
    validation_predictions["split"] = "validation"
    predictions = test_frame[PREDICTION_CONTEXT_COLUMNS].copy()
    predictions["upstream_score"] = test_scores
    predictions["split"] = "test"
    manifest["matured_training_rows"] = len(train)
    del (
        train,
        oof_train,
        validation_frame,
        test_frame,
        validation_scores,
        test_scores,
    )
    gc.collect()
    router = selection.policy
    review_predictions = pd.concat(
        [oof_predictions, validation_predictions, predictions], ignore_index=True
    )
    review_predictions["route_action"] = router.apply(review_predictions)
    predictions = review_predictions.loc[review_predictions["split"] == "test"].copy()
    validation_routed = review_predictions.loc[review_predictions["split"] == "validation"].copy()

    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    print("[7/7] Writing compact artifacts", flush=True)
    model_path = artifacts / "model.joblib"
    joblib.dump(model, model_path)
    prediction_columns = [
        *PREDICTION_CONTEXT_COLUMNS[:5],
        "upstream_score",
        "route_action",
        "split",
        *PREDICTION_CONTEXT_COLUMNS[5:],
    ]
    public_prediction_columns = [column for column in prediction_columns if column != "is_fraud"]
    predictions[public_prediction_columns].to_parquet(
        artifacts / "test_predictions.parquet", index=False
    )
    review_predictions[public_prediction_columns].to_parquet(
        artifacts / "review_predictions.parquet", index=False
    )
    (artifacts / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8"
    )
    router_report = {
        "policy": asdict(selection.policy),
        "validation": {
            "review_rate": selection.review_rate,
            "upstream_block_rate": selection.upstream_block_rate,
            "fraud_value_covered_by_block_or_review": (
                selection.fraud_value_covered_by_block_or_review
            ),
            "fraud_count_covered_by_block_or_review": (
                selection.fraud_count_covered_by_block_or_review
            ),
            "legitimate_value_block_rate": selection.legitimate_value_block_rate,
            "block_precision": selection.block_precision,
            "block_threshold_candidates": candidate_routing[selected_model][
                "block_threshold_candidates"
            ],
            "review_lower_candidates": candidate_routing[selected_model]["review_lower_candidates"],
        },
    }
    (artifacts / "router_policy.json").write_text(
        json.dumps(router_report, indent=2), encoding="utf-8"
    )
    results = {
        "selected_model": selected_model,
        "selection_metric": selection_metric,
        "candidate_validation": candidate_metrics,
        "candidate_routing": candidate_routing,
        "validation": validation_metrics,
        "operating_threshold": threshold,
        "validation_routing": _routing_diagnostics(validation_routed),
        "route_distribution": predictions["route_action"].value_counts(normalize=True).to_dict(),
        "review_training_rows": int(
            (
                (review_predictions["split"] == "train_oof")
                & (review_predictions["route_action"] == "review")
            ).sum()
        ),
    }
    (artifacts / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    artifact_manifest = {
        "model_sha256": _sha256(model_path),
        "feature_columns": selected_feature_columns.all,
        "feature_counts": {
            "numeric": len(selected_feature_columns.numeric),
            "categorical": len(selected_feature_columns.categorical),
            "total": len(selected_feature_columns.all),
        },
        "model_candidates": candidate_names,
        "selected_model": selected_model,
        "selection_metric": selection_metric,
        "operating_threshold": threshold,
        "router_policy": asdict(selection.policy),
        "configuration_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    (artifacts / "artifact_manifest.json").write_text(
        json.dumps(artifact_manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


def _prompt_builder_from_config(
    prompt_config: dict[str, Any], project_root: Path
) -> FraudPromptBuilder:
    component_values = prompt_config.get("components", {})
    return FraudPromptBuilder(
        project_root / prompt_config["guidance_path"],
        project_root / prompt_config["calibration_path"],
        prompt_version=str(prompt_config["version"]),
        target_input_tokens=int(prompt_config["target_input_tokens"]),
        components=PromptComponents(
            include_history=bool(component_values.get("include_history", True)),
            include_historical_summary=bool(
                component_values.get("include_historical_summary", True)
            ),
            include_guidance=bool(component_values.get("include_guidance", True)),
            include_calibration_examples=bool(
                component_values.get("include_calibration_examples", True)
            ),
            include_upstream_context=bool(component_values.get("include_upstream_context", False)),
        ),
    )


def command_build_prompts(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    predictions = pd.read_parquet(args.predictions)
    validation_start = pd.to_datetime(
        predictions.loc[predictions["split"].eq("validation"), "event_time"], utc=True
    ).min()
    predictions = predictions.loc[predictions["split"].isin(args.splits)].copy()
    if predictions.empty:
        raise ValueError(f"No routed predictions for requested splits: {args.splits}")
    import pyarrow.parquet as pq

    available = set(pq.ParquetFile(args.data).schema.names)
    prompt_columns = [
        column
        for column in (*CANONICAL_COLUMNS, "payment_method", "destination_id", "device_id")
        if column in available
    ]
    last_event_time = pd.to_datetime(predictions["event_time"], utc=True).max()
    raw = pd.read_parquet(
        args.data,
        columns=prompt_columns,
        filters=[("event_time", "<=", last_event_time)],
    )
    if predictions["split"].eq("train_oof").any():
        if pd.isna(validation_start):
            raise ValueError("Validation start is required to check training label maturity")
        label_available = pd.Series(
            raw["label_available_time"].to_numpy(), index=raw["transaction_id"]
        )
        training_rows = predictions["split"].eq("train_oof")
        training_label_time = pd.to_datetime(
            predictions.loc[training_rows, "transaction_id"].map(label_available),
            utc=True,
        )
        if training_label_time.isna().any():
            raise ValueError("Some training prompt IDs are missing label availability times")
        matured_ids = set(
            predictions.loc[training_rows].loc[
                training_label_time.le(validation_start), "transaction_id"
            ]
        )
        predictions = predictions.loc[
            ~training_rows | predictions["transaction_id"].isin(matured_ids)
        ].copy()
    project_root = Path(args.config).resolve().parent.parent
    prompt_config = config["prompt"]
    if args.prompt_variant_name:
        if not args.prompt_variants:
            raise ValueError("--prompt-variants is required with --prompt-variant-name")
        variants = load_prompt_variants(args.prompt_variants, project_root=project_root)
        selected = [variant for variant in variants if variant.name == args.prompt_variant_name]
        if len(selected) != 1:
            names = ", ".join(variant.name for variant in variants)
            raise ValueError(
                f"Unknown prompt variant {args.prompt_variant_name!r}; available: {names}"
            )
        prompt_builder = selected[0].builder
    else:
        prompt_builder = _prompt_builder_from_config(prompt_config, project_root)
    prompts = iter_review_prompts(
        raw,
        predictions,
        prompt_builder=prompt_builder,
        history_size=int(config["prompt"]["history_size"]),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for prompt in prompts:
            handle.write(json.dumps(prompt, separators=(",", ":")) + "\n")
            count += 1
    print(json.dumps({"output": str(output), "review_prompts": count}, indent=2))


def command_build_prompt_variants(args: argparse.Namespace) -> None:
    """Render validation prompt ablations over one identical routed cohort."""
    config = load_config(args.config)
    raw = pd.read_parquet(args.data)
    predictions = pd.read_parquet(args.predictions)
    predictions = predictions.loc[predictions["split"].isin(args.splits)].copy()
    project_root = Path(args.config).resolve().parent.parent
    variants = load_prompt_variants(args.variants, project_root=project_root)
    if args.names:
        requested = set(args.names)
        variants = [variant for variant in variants if variant.name in requested]
        missing = requested.difference(variant.name for variant in variants)
        if missing:
            raise ValueError(f"Unknown prompt variants: {sorted(missing)}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {"splits": list(args.splits), "variants": {}}
    expected_ids: list[str] | None = None
    for variant in variants:
        prompts = render_review_prompts(
            raw,
            predictions,
            prompt_builder=variant.builder,
            history_size=int(config["prompt"]["history_size"]),
        )
        transaction_ids = [str(row["transaction_id"]) for row in prompts]
        if expected_ids is None:
            expected_ids = transaction_ids
        elif transaction_ids != expected_ids:
            raise ValueError(
                f"Prompt variant {variant.name} does not preserve the identical routed cohort"
            )

        output = output_dir / f"{variant.name}.jsonl"
        with output.open("w", encoding="utf-8") as handle:
            for prompt in prompts:
                handle.write(json.dumps(prompt, separators=(",", ":")) + "\n")
        manifest["variants"][variant.name] = {
            **variant.manifest(),
            "output": str(output),
            "rows": len(prompts),
            "cohort_sha256": cohort_sha256(transaction_ids),
            "file_sha256": _sha256(output),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **manifest}, indent=2))


def command_build_prompt_calibration(args: argparse.Namespace) -> None:
    """Build v3 few-shot examples from matured train_oof review rows."""
    config = load_config(args.config)
    result = build_matured_calibration_examples(
        canonical_data_path=args.data,
        predictions_path=args.predictions,
        guidance_path=args.guidance,
        seed_calibration_path=args.seed_calibration,
        output_path=args.output,
        manifest_path=args.manifest,
        prompt_version=args.prompt_version,
        target_input_tokens=int(args.target_input_tokens),
        history_size=int(config["prompt"]["history_size"]),
    )
    print(json.dumps(result, indent=2))


def command_freeze_benchmark(args: argparse.Namespace) -> None:
    result = freeze_benchmark(
        spec_path=args.spec,
        canonical_data_path=args.data,
        predictions_path=args.predictions,
        split_manifest_path=args.split_manifest,
        router_policy_path=args.router_policy,
        upstream_artifact_manifest_path=args.upstream_artifact_manifest,
        prompt_selection_report_path=args.prompt_selection_report,
        selected_prompt_manifest_path=args.selected_prompt_manifest,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))


def command_verify_benchmark(args: argparse.Namespace) -> None:
    print(json.dumps(verify_frozen_benchmark(args.benchmark_dir), indent=2))


def command_score_benchmark(args: argparse.Namespace) -> None:
    outputs: dict[str, Path] = {}
    for value in args.system:
        if "=" not in value:
            raise ValueError("Each --system must use NAME=/path/to/outputs.parquet")
        name, path = value.split("=", 1)
        if not name or not path or name in outputs:
            raise ValueError(f"Invalid or duplicate --system value: {value}")
        outputs[name] = Path(path)
    report = score_frozen_benchmark(
        benchmark_dir=args.benchmark_dir,
        outputs_by_system=outputs,
        split=args.split,
        unseal_test=args.unseal_test,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "gate_results": report["gate_results"]}, indent=2))


def command_freeze_upstream_bundle(args: argparse.Namespace) -> None:
    result = freeze_upstream_bundle(
        config_path=args.config,
        workspace_root=args.workspace_root,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, indent=2))


def command_verify_upstream_bundle(args: argparse.Namespace) -> None:
    print(json.dumps(verify_upstream_bundle(args.bundle_dir), indent=2))


def command_install_upstream_bundle(args: argparse.Namespace) -> None:
    result = install_upstream_bundle(
        bundle_dir=args.bundle_dir,
        workspace_root=args.workspace_root,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Traditional + LLM fraud reproduction guide")
    commands = parser.add_subparsers(dest="command", required=True)

    simulate = commands.add_parser("simulate", help="Generate pipeline-development transactions")
    simulate.add_argument("--config", required=True)
    simulate.add_argument("--output", required=True)
    simulate.set_defaults(func=command_simulate)

    canonicalize = commands.add_parser(
        "canonicalize", help="Map a supported public dataset to the event contract"
    )
    canonicalize.add_argument(
        "--source", choices=["ieee-cis", "fraud-handbook", "paysim"], required=True
    )
    canonicalize.add_argument("--input", required=True)
    canonicalize.add_argument("--output", required=True)
    canonicalize.add_argument("--label-delay-days", type=int, default=30)
    canonicalize.add_argument(
        "--timeline-origin",
        help="IEEE-CIS/PaySim; ISO-8601 timestamp with timezone for relative time zero",
    )
    canonicalize.set_defaults(func=command_canonicalize)

    canonicalize_baf = commands.add_parser(
        "canonicalize-baf",
        help="Validate Feedzai BAF Base and create the application contract",
    )
    canonicalize_baf.add_argument("--input", required=True)
    canonicalize_baf.add_argument("--output", required=True)
    canonicalize_baf.set_defaults(func=command_canonicalize_baf)

    baseline = commands.add_parser("train-baseline", help="Train the traditional fraud baseline")
    baseline.add_argument("--config", required=True)
    baseline.add_argument("--data", required=True)
    baseline.add_argument("--artifacts-dir", required=True)
    baseline.set_defaults(func=command_train_baseline)

    baf_upstream = commands.add_parser(
        "train-baf-upstream",
        help="Train the calibrated BAF LightGBM and low-confidence router",
    )
    baf_upstream.add_argument("--config", required=True)
    baf_upstream.add_argument("--data", required=True)
    baf_upstream.add_argument("--artifacts-dir", required=True)
    baf_upstream.set_defaults(func=command_train_baf_upstream)

    prompts = commands.add_parser("build-prompts", help="Render prompts for routed transactions")
    prompts.add_argument("--config", required=True)
    prompts.add_argument("--data", required=True)
    prompts.add_argument("--predictions", required=True)
    prompts.add_argument("--output", required=True)
    prompts.add_argument(
        "--prompt-variants",
        help="Variant registry used with --prompt-variant-name",
    )
    prompts.add_argument(
        "--prompt-variant-name",
        help="Render this frozen prompt variant instead of configs/base.yaml prompt",
    )
    prompts.add_argument(
        "--splits",
        nargs="+",
        default=["train_oof", "validation"],
        choices=["train_oof", "validation", "test"],
        help="Test must be rendered only after the experiment is frozen",
    )
    prompts.set_defaults(func=command_build_prompts)

    baf_prompts = commands.add_parser(
        "build-baf-prompts",
        help="Render the fixed BAF application-review prompt contract",
    )
    baf_prompts.add_argument("--config", required=True)
    baf_prompts.add_argument("--data", required=True)
    baf_prompts.add_argument("--predictions", required=True)
    baf_prompts.add_argument("--output", required=True)
    baf_prompts.add_argument(
        "--balance-ground-truth",
        action="store_true",
        help="Deterministically balance train_oof review prompts before rendering",
    )
    baf_prompts.add_argument(
        "--splits",
        nargs="+",
        default=["train_oof", "validation"],
        choices=["train_oof", "validation", "test"],
    )
    baf_prompts.set_defaults(func=command_build_baf_prompts)

    baf_profile = commands.add_parser(
        "build-baf-semantic-profile",
        help="Fit train-only semantic and statistical context for BAF diagnostics",
    )
    baf_profile.add_argument("--data", required=True)
    baf_profile.add_argument("--predictions", required=True)
    baf_profile.add_argument("--output", required=True)
    baf_profile.add_argument("--split", choices=["train_oof"], default="train_oof")
    baf_profile.add_argument("--prior-strength", type=float, default=100.0)
    baf_profile.add_argument("--quantile-bins", type=int, default=10)
    baf_profile.set_defaults(func=command_build_baf_semantic_profile)

    baf_diagnostic_prompts = commands.add_parser(
        "build-baf-diagnostic-prompts",
        help="Build a balanced real-row BAF semantic diagnostic sample",
    )
    baf_diagnostic_prompts.add_argument("--config", required=True)
    baf_diagnostic_prompts.add_argument("--data", required=True)
    baf_diagnostic_prompts.add_argument("--predictions", required=True)
    baf_diagnostic_prompts.add_argument("--profile", required=True)
    baf_diagnostic_prompts.add_argument("--output", required=True)
    baf_diagnostic_prompts.add_argument("--split", choices=["validation"], default="validation")
    baf_diagnostic_prompts.add_argument("--score-quantiles", type=int, default=5)
    baf_diagnostic_prompts.add_argument("--per-label-per-quantile", type=int, default=10)
    baf_diagnostic_prompts.add_argument("--sample-size", type=int, default=100)
    baf_diagnostic_prompts.add_argument("--seed", type=int, default=2026)
    baf_diagnostic_prompts.set_defaults(func=command_build_baf_diagnostic_prompts)

    baf_semantic_prompts = commands.add_parser(
        "build-baf-semantic-prompts",
        help="Render an approved full-cohort BAF semantic-profile prompt",
    )
    baf_semantic_prompts.add_argument("--config", required=True)
    baf_semantic_prompts.add_argument("--data", required=True)
    baf_semantic_prompts.add_argument("--predictions", required=True)
    baf_semantic_prompts.add_argument("--profile", required=True)
    baf_semantic_prompts.add_argument("--approval-manifest", required=True)
    baf_semantic_prompts.add_argument("--output", required=True)
    baf_semantic_prompts.add_argument("--split", choices=["validation"], default="validation")
    baf_semantic_prompts.set_defaults(func=command_build_baf_semantic_prompts)

    prompt_variants = commands.add_parser(
        "build-prompt-variants",
        help="Render versioned prompt ablations over one routed cohort",
    )
    prompt_variants.add_argument("--config", required=True)
    prompt_variants.add_argument("--variants", required=True)
    prompt_variants.add_argument("--data", required=True)
    prompt_variants.add_argument("--predictions", required=True)
    prompt_variants.add_argument("--output-dir", required=True)
    prompt_variants.add_argument(
        "--names",
        nargs="+",
        help="Optional subset of declared variant names to render",
    )
    prompt_variants.add_argument(
        "--splits",
        nargs="+",
        default=["validation"],
        choices=["train_oof", "validation", "test"],
        help="Use validation for prompt selection; do not render test before freezing",
    )
    prompt_variants.set_defaults(func=command_build_prompt_variants)

    prompt_calibration = commands.add_parser(
        "build-prompt-calibration",
        help="Build label-matured train_oof few-shot examples for prompt repair",
    )
    prompt_calibration.add_argument("--config", required=True)
    prompt_calibration.add_argument("--data", required=True)
    prompt_calibration.add_argument("--predictions", required=True)
    prompt_calibration.add_argument("--guidance", required=True)
    prompt_calibration.add_argument("--seed-calibration", required=True)
    prompt_calibration.add_argument("--output", required=True)
    prompt_calibration.add_argument("--manifest", required=True)
    prompt_calibration.add_argument("--prompt-version", default="onramp-context-v3")
    prompt_calibration.add_argument("--target-input-tokens", type=int, default=7000)
    prompt_calibration.set_defaults(func=command_build_prompt_calibration)

    freeze = commands.add_parser(
        "freeze-benchmark",
        help="Freeze the public contextual-fraud benchmark before model training",
    )
    freeze.add_argument("--spec", required=True)
    freeze.add_argument("--data", required=True, help="Canonical transaction Parquet")
    freeze.add_argument("--predictions", required=True, help="Frozen review predictions")
    freeze.add_argument("--split-manifest", required=True)
    freeze.add_argument("--router-policy", required=True)
    freeze.add_argument("--upstream-artifact-manifest", required=True)
    freeze.add_argument("--prompt-selection-report", required=True)
    freeze.add_argument("--selected-prompt-manifest", required=True)
    freeze.add_argument("--output-dir", required=True)
    freeze.set_defaults(func=command_freeze_benchmark)

    verify = commands.add_parser(
        "verify-benchmark", help="Recompute hashes and cohort checks for a frozen benchmark"
    )
    verify.add_argument("--benchmark-dir", required=True)
    verify.set_defaults(func=command_verify_benchmark)

    score = commands.add_parser(
        "score-benchmark",
        help="Score reviewer outputs on the frozen validation or sealed test cohort",
    )
    score.add_argument("--benchmark-dir", required=True)
    score.add_argument("--split", choices=["validation", "test"], required=True)
    score.add_argument(
        "--system",
        action="append",
        required=True,
        metavar="NAME=PARQUET",
        help="Repeat once per reviewer system",
    )
    score.add_argument("--output", required=True)
    score.add_argument(
        "--unseal-test",
        action="store_true",
        help="Explicitly acknowledge the one-time final-test access",
    )
    score.set_defaults(func=command_score_benchmark)

    baf_score = commands.add_parser(
        "score-baf-reviewers",
        help="Score Base/SFT/GRPO reviewer outputs on the BAF policy",
    )
    baf_score.add_argument("--data", required=True)
    baf_score.add_argument("--predictions", required=True)
    baf_score.add_argument("--split", choices=["validation", "test"], required=True)
    baf_score.add_argument(
        "--system",
        action="append",
        required=True,
        metavar="NAME=PARQUET",
    )
    baf_score.add_argument("--block-at-or-above", type=int, default=5)
    baf_score.add_argument("--invalid-fallback", choices=["allow", "block"], default="allow")
    baf_score.add_argument("--output", required=True)
    baf_score.set_defaults(func=command_score_baf_reviewers)

    freeze_upstream = commands.add_parser(
        "freeze-upstream-bundle",
        help="Package a frozen traditional fraud stack for the Agent-first track",
    )
    freeze_upstream.add_argument("--config", required=True)
    freeze_upstream.add_argument("--workspace-root", required=True)
    freeze_upstream.add_argument("--output-dir", required=True)
    freeze_upstream.set_defaults(func=command_freeze_upstream_bundle)

    verify_upstream = commands.add_parser(
        "verify-upstream-bundle",
        help="Verify all files and contracts in a frozen upstream bundle",
    )
    verify_upstream.add_argument("--bundle-dir", required=True)
    verify_upstream.set_defaults(func=command_verify_upstream_bundle)

    install_upstream = commands.add_parser(
        "install-upstream-bundle",
        help="Install a verified upstream bundle into stable workspace paths",
    )
    install_upstream.add_argument("--bundle-dir", required=True)
    install_upstream.add_argument("--workspace-root", required=True)
    install_upstream.add_argument("--overwrite", action="store_true")
    install_upstream.set_defaults(func=command_install_upstream_bundle)
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
