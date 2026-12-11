from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from fraud_detection.baf.data import BAF_CATEGORICAL_FEATURES, BAF_NUMERIC_FEATURES
from fraud_detection.baf.diagnostics import (
    BafDiagnosticPromptBuilder,
    build_baf_semantic_profile,
    build_prompt_perturbations,
    render_baf_diagnostic_prompts,
    render_baf_semantic_review_prompts,
    select_baf_diagnostic_sample,
    semantic_profile_sha256,
)
from fraud_detection.cli import command_build_baf_semantic_prompts


def _diagnostic_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = 400
    applications = pd.DataFrame(
        {
            "application_id": [f"app_{index:04d}" for index in range(rows)],
            "application_month": [2] * 200 + [6] * 200,
            "is_fraud": [index % 2 for index in range(rows)],
        }
    )
    for offset, field in enumerate(BAF_NUMERIC_FEATURES):
        applications[field] = (
            np.linspace(0.1 + offset, 100.0 + offset, rows) + (np.arange(rows) % 7)
        )
    applications.loc[0, "prev_address_months_count"] = -1
    applications.loc[0, "intended_balcon_amount"] = -1
    categorical_values = {
        "payment_type": ("AA", "AB"),
        "employment_status": ("CA", "CB"),
        "email_is_free": (0, 1),
        "housing_status": ("BA", "BB"),
        "phone_home_valid": (0, 1),
        "phone_mobile_valid": (1, 0),
        "has_other_cards": (0, 1),
        "foreign_request": (0, 1),
        "source": ("INTERNET", "APP"),
        "device_os": ("windows", "linux"),
        "keep_alive_session": (0, 1),
    }
    for field in BAF_CATEGORICAL_FEATURES:
        choices = categorical_values[field]
        applications[field] = [choices[index % 2] for index in range(rows)]
    predictions = applications[["application_id", "application_month"]].copy()
    predictions["upstream_score"] = np.concatenate(
        [np.linspace(0.01, 0.99, 200), np.linspace(0.01, 0.99, 200)]
    )
    predictions["split"] = ["train_oof"] * 200 + ["validation"] * 200
    predictions["route_action"] = "review"
    predictions["upstream_only_block"] = False
    return applications, predictions


def test_semantic_profile_is_train_only_hashed_and_marks_anonymous_codes() -> None:
    applications, predictions = _diagnostic_fixture()
    profile = build_baf_semantic_profile(applications, predictions)

    assert profile["source_split"] == "train_oof"
    assert profile["rows"] == 200
    assert profile["profile_sha256"] == semantic_profile_sha256(profile)
    assert profile["fields"]["housing_status"]["anonymized"] is True
    assert profile["fields"]["employment_status"]["anonymized"] is True
    assert set(profile["fields"]["email_is_free"]["values"]) == {"False", "True"}
    assert "BA" in profile["fields"]["housing_status"]["values"]
    with pytest.raises(ValueError, match="train_oof"):
        build_baf_semantic_profile(applications, predictions, split="validation")


def test_diagnostic_sample_is_balanced_inside_every_score_quantile() -> None:
    applications, predictions = _diagnostic_fixture()
    sample = select_baf_diagnostic_sample(applications, predictions)

    assert len(sample) == 100
    counts = sample.groupby(["score_quantile", "is_fraud"]).size()
    assert counts.eq(10).all()


def test_diagnostic_prompts_hide_labels_and_include_train_reference_context() -> None:
    applications, predictions = _diagnostic_fixture()
    profile = build_baf_semantic_profile(applications, predictions)
    records = render_baf_diagnostic_prompts(applications, predictions, profile)

    assert len(records) == 100
    assert {record["ground_truth"] for record in records} == {0, 1}
    first = records[0]
    visible = json.dumps(
        {
            "decision": first["decision_messages"],
            "explanation": first["explanation_messages"],
        }
    )
    assert "ground_truth" not in visible
    assert "is_fraud" not in visible
    assert "marked anon have no published literal meaning" in visible
    assert first["approximate_tokens"] <= 2048
    housing = first["payload"]["applicant_profile"]["housing_status"]
    assert housing["anon"] is True
    assert "rate" in housing
    assert "meaning" not in housing
    assert "reference_fields" not in visible


def test_prompt_builder_rejects_modified_profile_and_perturbations_are_scoped() -> None:
    applications, predictions = _diagnostic_fixture()
    profile = build_baf_semantic_profile(applications, predictions)
    modified = json.loads(json.dumps(profile))
    modified["rows"] += 1
    with pytest.raises(ValueError, match="hash"):
        BafDiagnosticPromptBuilder(modified)

    record = render_baf_diagnostic_prompts(applications, predictions, profile)[0]
    perturbations = build_prompt_perturbations(
        record,
        ["housing_status", "credit_risk_score", "device_os"],
    )
    assert len(perturbations) == 12
    assert perturbations[0]["perturbation"] == "withhold:upstream_context"
    assert {item["perturbation"] for item in perturbations if item["perturbation"].startswith("reference:")} == {
        "reference:housing_status",
        "reference:credit_risk_score",
        "reference:device_os",
    }
    housing_perturbation = next(
        item for item in perturbations if item["perturbation"] == "reference:housing_status"
    )
    replacement_payload = json.loads(housing_perturbation["decision_messages"][-1]["content"])
    assert replacement_payload["applicant_profile"]["housing_status"] == record[
        "reference_fields"
    ]["applicant_profile"]["housing_status"]


def test_approved_semantic_prompt_is_separate_from_diagnostic_output_contract() -> None:
    applications, predictions = _diagnostic_fixture()
    profile = build_baf_semantic_profile(applications, predictions)
    records = render_baf_semantic_review_prompts(applications, predictions, profile)

    assert len(records) == 200
    assert records[0]["prompt_version"] == "baf-application-review-v2"
    assert "messages" in records[0]
    assert "explanation_messages" not in records[0]
    assert records[0]["profile_sha256"] == profile["profile_sha256"]


def test_full_semantic_prompt_cli_requires_matching_manual_approval(tmp_path) -> None:
    applications, predictions = _diagnostic_fixture()
    profile = build_baf_semantic_profile(applications, predictions)
    data_path = tmp_path / "applications.parquet"
    predictions_path = tmp_path / "predictions.parquet"
    profile_path = tmp_path / "profile.json"
    approval_path = tmp_path / "approval.json"
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "semantic.jsonl"
    applications.to_parquet(data_path, index=False)
    predictions.to_parquet(predictions_path, index=False)
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    config_path.write_text(
        "prompt:\n  version: baf-application-review-v1\n  target_input_tokens: 2048\n",
        encoding="utf-8",
    )
    values = argparse.Namespace(
        config=str(config_path),
        data=str(data_path),
        predictions=str(predictions_path),
        profile=str(profile_path),
        approval_manifest=str(approval_path),
        output=str(output_path),
        split="validation",
    )
    approval_path.write_text(json.dumps({"approved": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="manual approval"):
        command_build_baf_semantic_prompts(values)

    approval_path.write_text(
        json.dumps(
            {
                "approved": True,
                "approved_prompt_version": "baf-application-review-v2",
                "profile_sha256": profile["profile_sha256"],
            }
        ),
        encoding="utf-8",
    )
    command_build_baf_semantic_prompts(values)
    assert output_path.exists()
    assert len(output_path.read_text().splitlines()) == 200
