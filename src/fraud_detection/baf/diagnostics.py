from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.baf.data import BAF_CATEGORICAL_FEATURES, BAF_NUMERIC_FEATURES
from fraud_detection.baf.prompt import (
    BAF_BOOLEAN_FIELDS,
    BAF_MINUS_ONE_IS_MISSING,
    BAF_NEGATIVE_IS_MISSING,
    BAF_PROMPT_GROUPS,
    _render_value,
)

BAF_DIAGNOSTIC_VERSION = "baf-semantic-profile-diagnostic-v2"
BAF_SEMANTIC_PROMPT_VERSION = "baf-application-review-v2"
BAF_SEMANTIC_PROFILE_VERSION = "baf-semantic-profile-v1"

_DIAGNOSTIC_PAYLOAD_SCHEMA_VERSION = "compact-stat-context-v1"
_STAT_LEGEND = {
    "v": "observed value",
    "pct": "percentile in earlier train-review rows",
    "n": "earlier train-review rows with this category",
    "rate": "smoothed fraud rate in its earlier train-review bin/category",
    "lift": "rate divided by earlier train-review base rate",
    "anon": "category code is anonymized; do not infer a literal meaning",
}

_ANONYMIZED_CATEGORICAL_FIELDS = frozenset(
    {"payment_type", "employment_status", "housing_status"}
)

_FIELD_DEFINITIONS: dict[str, tuple[str, str]] = {
    "income": ("Applicant annual-income quantile.", "quantile"),
    "name_email_similarity": (
        "Similarity between the applicant name and email; larger means more similar.",
        "0..1",
    ),
    "prev_address_months_count": ("Months at the previous registered address.", "months"),
    "current_address_months_count": ("Months at the current registered address.", "months"),
    "customer_age": ("Applicant age represented in decade bands.", "years"),
    "days_since_request": ("Days since the application request was initiated.", "days"),
    "intended_balcon_amount": ("Intended initial balance amount.", "dataset amount units"),
    "zip_count_4w": ("Applications associated with the same postal area in four weeks.", "count"),
    "velocity_6h": ("Dataset application-velocity measure over six hours.", "rate"),
    "velocity_24h": ("Dataset application-velocity measure over 24 hours.", "rate"),
    "velocity_4w": ("Dataset application-velocity measure over four weeks.", "rate"),
    "bank_branch_count_8w": ("Applications at the selected branch in eight weeks.", "count"),
    "date_of_birth_distinct_emails_4w": (
        "Distinct emails sharing the applicant date of birth in four weeks.",
        "count",
    ),
    "credit_risk_score": ("Internal application credit-risk score.", "score"),
    "bank_months_count": ("Age of the previous banking relationship.", "months"),
    "proposed_credit_limit": ("Proposed credit limit for the application.", "dataset amount units"),
    "session_length_in_minutes": ("Application-session duration.", "minutes"),
    "device_distinct_emails_8w": ("Distinct emails observed on the device in eight weeks.", "count"),
    "payment_type": ("An anonymized payment-type category.", "anonymous category"),
    "employment_status": ("An anonymized employment-status category.", "anonymous category"),
    "email_is_free": ("Whether the supplied email uses a free provider.", "boolean"),
    "housing_status": ("An anonymized current-housing-status category.", "anonymous category"),
    "phone_home_valid": ("Whether the supplied home phone is valid.", "boolean"),
    "phone_mobile_valid": ("Whether the supplied mobile phone is valid.", "boolean"),
    "has_other_cards": ("Whether the applicant has other cards with the bank.", "boolean"),
    "foreign_request": (
        "Whether the request origin country differs from the bank country.",
        "boolean",
    ),
    "source": ("Application source channel.", "category"),
    "device_os": ("Operating-system category reported for the device.", "category"),
    "keep_alive_session": ("Whether the applicant selected persistent login.", "boolean"),
}

_DIAGNOSTIC_SYSTEM = """Review bank-account-application fraud using only supplied evidence.
Training context comes from earlier train-OOF review data: it is associational, not causal or ground
truth. Values marked anon have no published literal meaning; never invent one for BA, CA,
or similar codes. Treat upstream probability as a prior, not a verdict. Require multiple supporting
signals for high risk. Missing evidence alone is not fraud.

Risk levels:
1. Strongly consistent with a legitimate application.
2. Mostly legitimate with one weak anomaly.
3. Material uncertainty or conflicting evidence.
4. Likely fraud, but insufficient for automatic rejection.
5. Strong, mutually supporting fraud evidence suitable for automatic rejection.

Return exactly one line: RISK_LEVEL: N where N is an integer from 1 to 5."""

_EXPLANATION_SYSTEM = """Produce a compact audit record using only supplied fields and train
context. Never guess meanings for anonymous codes. Do not provide hidden chain-of-thought.
Return only one JSON object with keys risk_level, decision_summary, supporting_evidence,
counterevidence, upstream_signal_interpretation, and uncertainties. Each evidence item must contain
field, observed_value, and interpretation. Cite at most four supporting and four counterevidence
items. risk_level must be an integer from 1 through 5."""


@dataclass(frozen=True)
class BafDiagnosticPromptPackage:
    decision_messages: list[dict[str, str]]
    explanation_messages: list[dict[str, str]]
    payload: dict[str, Any]
    reference_fields: dict[str, dict[str, dict[str, Any]]]
    prompt_version: str
    profile_sha256: str
    template_sha256: str
    approximate_tokens: int


def build_baf_semantic_profile(
    applications: pd.DataFrame,
    routed_predictions: pd.DataFrame,
    *,
    split: str = "train_oof",
    prior_strength: float = 100.0,
    quantile_bins: int = 10,
) -> dict[str, Any]:
    """Fit model-visible reference context on one strictly earlier review cohort."""
    if split != "train_oof":
        raise ValueError("The semantic profile must be fitted on split='train_oof'")
    if prior_strength <= 0:
        raise ValueError("prior_strength must be positive")
    if quantile_bins < 2:
        raise ValueError("quantile_bins must be at least 2")
    selected = routed_predictions.loc[
        routed_predictions["split"].eq(split)
        & routed_predictions["route_action"].eq("review"),
        ["application_id"],
    ]
    cohort = selected.merge(
        applications[["application_id", "is_fraud", *BAF_NUMERIC_FEATURES, *BAF_CATEGORICAL_FEATURES]],
        on="application_id",
        how="left",
        validate="one_to_one",
    )
    if cohort.empty or cohort["is_fraud"].isna().any():
        raise ValueError("The train_oof review cohort is empty or has missing labels")
    labels = cohort["is_fraud"].astype(int)
    if set(labels.unique()) != {0, 1}:
        raise ValueError("The semantic-profile cohort must contain both classes")
    base_rate = float(labels.mean())
    fields: dict[str, Any] = {}
    for field in BAF_CATEGORICAL_FEATURES:
        values: dict[str, Any] = {}
        for raw_value, group in cohort.groupby(field, dropna=False, sort=True):
            key = _categorical_profile_key(field, raw_value)
            values[key] = _rate_summary(
                group["is_fraud"],
                total_rows=len(cohort),
                base_rate=base_rate,
                prior_strength=prior_strength,
            )
        mode = _categorical_profile_key(field, cohort[field].astype(str).mode().iloc[0])
        meaning, unit = _FIELD_DEFINITIONS[field]
        fields[field] = {
            "kind": "categorical",
            "meaning": meaning,
            "unit": unit,
            "anonymized": field in _ANONYMIZED_CATEGORICAL_FIELDS,
            "reference_value": mode,
            "values": values,
        }
    for field in BAF_NUMERIC_FEATURES:
        numeric = pd.to_numeric(cohort[field], errors="raise").astype(float)
        missing = _missing_mask(field, numeric)
        observed = numeric.loc[~missing]
        if observed.empty:
            raise ValueError(f"No observed values remain for numeric field {field}")
        requested_quantiles = min(quantile_bins, int(observed.nunique()))
        if requested_quantiles < 2:
            raise ValueError(f"Numeric field {field} cannot form diagnostic quantiles")
        bin_codes, bin_edges = pd.qcut(
            observed,
            q=requested_quantiles,
            labels=False,
            retbins=True,
            duplicates="drop",
        )
        bin_summaries: list[dict[str, Any]] = []
        for bin_index in range(len(bin_edges) - 1):
            index = bin_codes.index[bin_codes.eq(bin_index)]
            summary = _rate_summary(
                cohort.loc[index, "is_fraud"],
                total_rows=len(cohort),
                base_rate=base_rate,
                prior_strength=prior_strength,
            )
            summary.update(
                {
                    "bin": int(bin_index),
                    "lower": float(bin_edges[bin_index]),
                    "upper": float(bin_edges[bin_index + 1]),
                }
            )
            bin_summaries.append(summary)
        percentile_grid = [float(value) for value in np.quantile(observed, np.linspace(0, 1, 101))]
        missing_summary = (
            _rate_summary(
                cohort.loc[missing, "is_fraud"],
                total_rows=len(cohort),
                base_rate=base_rate,
                prior_strength=prior_strength,
            )
            if missing.any()
            else None
        )
        meaning, unit = _FIELD_DEFINITIONS[field]
        fields[field] = {
            "kind": "numeric",
            "meaning": meaning,
            "unit": unit,
            "anonymized": False,
            "reference_value": float(observed.median()),
            "observed_min": float(observed.min()),
            "observed_max": float(observed.max()),
            "percentile_grid": percentile_grid,
            "bins": bin_summaries,
            "missing": missing_summary,
        }
    profile: dict[str, Any] = {
        "profile_version": BAF_SEMANTIC_PROFILE_VERSION,
        "source_split": split,
        "source_population": "route_action=review",
        "rows": len(cohort),
        "fraud_rows": int(labels.sum()),
        "base_fraud_rate": base_rate,
        "prior_strength": float(prior_strength),
        "quantile_bins": int(quantile_bins),
        "fields": fields,
    }
    profile["profile_sha256"] = semantic_profile_sha256(profile)
    return profile


def semantic_profile_sha256(profile: Mapping[str, Any]) -> str:
    values = dict(profile)
    values.pop("profile_sha256", None)
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_baf_diagnostic_sample(
    applications: pd.DataFrame,
    routed_predictions: pd.DataFrame,
    *,
    split: str = "validation",
    score_quantiles: int = 5,
    per_label_per_quantile: int = 10,
    random_state: int = 2026,
) -> pd.DataFrame:
    """Select a deterministic balanced diagnostic set without exposing labels to prompts."""
    eligible = routed_predictions.loc[
        routed_predictions["split"].eq(split)
        & routed_predictions["route_action"].eq("review"),
        ["application_id", "upstream_score", "split"],
    ].merge(
        applications[["application_id", "is_fraud"]],
        on="application_id",
        how="left",
        validate="one_to_one",
    )
    if eligible.empty or eligible["is_fraud"].isna().any():
        raise ValueError("Diagnostic cohort is empty or has missing labels")
    eligible["score_quantile"] = pd.qcut(
        eligible["upstream_score"].rank(method="first"),
        q=score_quantiles,
        labels=False,
    ).astype(int)
    selected: list[pd.DataFrame] = []
    for quantile in range(score_quantiles):
        for label in (0, 1):
            group = eligible.loc[
                eligible["score_quantile"].eq(quantile)
                & eligible["is_fraud"].eq(label)
            ]
            if len(group) < per_label_per_quantile:
                raise ValueError(
                    f"Diagnostic stratum label={label}, score_quantile={quantile} has "
                    f"{len(group)} rows; requires {per_label_per_quantile}"
                )
            selected.append(group.sample(per_label_per_quantile, random_state=random_state))
    result = pd.concat(selected, ignore_index=True)
    return result.sample(frac=1, random_state=random_state).reset_index(drop=True)


class BafDiagnosticPromptBuilder:
    def __init__(self, profile: Mapping[str, Any], *, target_input_tokens: int = 2048) -> None:
        if profile.get("source_split") != "train_oof":
            raise ValueError("Diagnostic prompts require a train_oof semantic profile")
        expected_hash = semantic_profile_sha256(profile)
        if profile.get("profile_sha256") != expected_hash:
            raise ValueError("Semantic profile hash does not match its contents")
        self.profile = dict(profile)
        self.profile_sha256 = expected_hash
        self.target_input_tokens = int(target_input_tokens)
        schema = json.dumps(
            {
                "payload_schema": _DIAGNOSTIC_PAYLOAD_SCHEMA_VERSION,
                "stat_legend": _STAT_LEGEND,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        template = _DIAGNOSTIC_SYSTEM + _EXPLANATION_SYSTEM + schema + expected_hash
        self.template_sha256 = hashlib.sha256(template.encode("utf-8")).hexdigest()

    def build(
        self, application: Mapping[str, Any], *, upstream_score: float
    ) -> BafDiagnosticPromptPackage:
        score = float(upstream_score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("upstream_score must be finite and within [0, 1]")
        payload: dict[str, Any] = {
            "upstream_context": {
                "fraud_probability": _compact_number(score),
                "use": "prior_only",
            },
            "train_review_reference": {
                "rows": self.profile["rows"],
                "base_fraud_rate": _compact_number(self.profile["base_fraud_rate"]),
            },
            "stat_legend": _STAT_LEGEND,
        }
        reference_fields: dict[str, dict[str, dict[str, Any]]] = {}
        for group_name, group_fields in BAF_PROMPT_GROUPS:
            payload[group_name] = {}
            reference_fields[group_name] = {}
            for public_name, source_field in group_fields:
                rendered = _render_value(source_field, application[source_field])
                payload[group_name][public_name] = _compact_field_context(
                    source_field, rendered, self.profile
                )
                reference_value = self.profile["fields"][source_field]["reference_value"]
                rendered_reference = _render_value(source_field, reference_value)
                reference_fields[group_name][public_name] = _compact_field_context(
                    source_field, rendered_reference, self.profile
                )
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        decision = [
            {"role": "system", "content": _DIAGNOSTIC_SYSTEM},
            {"role": "user", "content": content},
        ]
        explanation = [
            {"role": "system", "content": _EXPLANATION_SYSTEM},
            {"role": "user", "content": content},
        ]
        approximate_tokens = max(
            1,
            int(
                max(
                    sum(len(message["content"]) for message in decision),
                    sum(len(message["content"]) for message in explanation),
                )
                / 2.0
            ),
        ) + 128
        if approximate_tokens > self.target_input_tokens:
            raise ValueError(
                f"Diagnostic prompt is approximately {approximate_tokens} tokens; "
                f"target is {self.target_input_tokens}"
            )
        return BafDiagnosticPromptPackage(
            decision_messages=decision,
            explanation_messages=explanation,
            payload=payload,
            reference_fields=reference_fields,
            prompt_version=BAF_DIAGNOSTIC_VERSION,
            profile_sha256=self.profile_sha256,
            template_sha256=self.template_sha256,
            approximate_tokens=approximate_tokens,
        )


def render_baf_diagnostic_prompts(
    applications: pd.DataFrame,
    routed_predictions: pd.DataFrame,
    profile: Mapping[str, Any],
    *,
    split: str = "validation",
    score_quantiles: int = 5,
    per_label_per_quantile: int = 10,
    random_state: int = 2026,
    target_input_tokens: int = 2048,
) -> list[dict[str, Any]]:
    sample = select_baf_diagnostic_sample(
        applications,
        routed_predictions,
        split=split,
        score_quantiles=score_quantiles,
        per_label_per_quantile=per_label_per_quantile,
        random_state=random_state,
    )
    joined = sample.merge(
        applications.drop(columns=["is_fraud"]),
        on="application_id",
        validate="one_to_one",
    )
    builder = BafDiagnosticPromptBuilder(profile, target_input_tokens=target_input_tokens)
    records: list[dict[str, Any]] = []
    for row in joined.to_dict("records"):
        package = builder.build(row, upstream_score=float(row["upstream_score"]))
        records.append(
            {
                "application_id": str(row["application_id"]),
                "split": str(row["split"]),
                "upstream_score": float(row["upstream_score"]),
                "score_quantile": int(row["score_quantile"]),
                "ground_truth": int(row["is_fraud"]),
                "decision_messages": package.decision_messages,
                "explanation_messages": package.explanation_messages,
                "payload": package.payload,
                "reference_fields": package.reference_fields,
                "prompt_version": package.prompt_version,
                "profile_sha256": package.profile_sha256,
                "template_sha256": package.template_sha256,
                "approximate_tokens": package.approximate_tokens,
            }
        )
    return records


def render_baf_semantic_review_prompts(
    applications: pd.DataFrame,
    routed_predictions: pd.DataFrame,
    profile: Mapping[str, Any],
    *,
    split: str = "validation",
    target_input_tokens: int = 2048,
) -> list[dict[str, Any]]:
    """Render an approved full-cohort one-line v2 prompt without diagnostic explanations."""
    selected = routed_predictions.loc[
        routed_predictions["split"].eq(split)
        & routed_predictions["route_action"].eq("review")
    ].merge(applications, on="application_id", validate="one_to_one")
    builder = BafDiagnosticPromptBuilder(profile, target_input_tokens=target_input_tokens)
    records: list[dict[str, Any]] = []
    for row in selected.to_dict("records"):
        package = builder.build(row, upstream_score=float(row["upstream_score"]))
        records.append(
            {
                "application_id": str(row["application_id"]),
                "split": str(row["split"]),
                "upstream_score": float(row["upstream_score"]),
                "ground_truth": int(row["is_fraud"]),
                "messages": package.decision_messages,
                "prompt_version": BAF_SEMANTIC_PROMPT_VERSION,
                "prompt_components": {
                    "upstream_context": True,
                    "current_application": True,
                    "train_only_semantic_profile": True,
                    "few_shot_examples": False,
                },
                "profile_sha256": package.profile_sha256,
                "template_sha256": package.template_sha256,
                "approximate_tokens": package.approximate_tokens,
            }
        )
    return records


def extract_cited_fields(explanation: Any) -> list[str]:
    if not isinstance(explanation, Mapping):
        return []
    result: list[str] = []
    for key in ("supporting_evidence", "counterevidence"):
        values = explanation.get(key, [])
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            continue
        for item in values:
            if isinstance(item, Mapping) and isinstance(item.get("field"), str):
                field = str(item["field"])
                if field not in result:
                    result.append(field)
    return result


def build_prompt_perturbations(
    record: Mapping[str, Any], cited_fields: Sequence[str]
) -> list[dict[str, Any]]:
    """Create deterministic group ablations and reference-value field replacements."""
    payload = json.loads(json.dumps(record["payload"]))
    reference_fields = record.get("reference_fields")
    if not isinstance(reference_fields, Mapping):
        raise TypeError("Diagnostic record is missing reference_fields")
    perturbations: list[dict[str, Any]] = []
    upstream = json.loads(json.dumps(payload))
    upstream["upstream_context"] = "WITHHELD_FOR_DIAGNOSTIC"
    perturbations.append(_perturbation_record(record, "withhold:upstream_context", upstream))
    for group_name, _ in BAF_PROMPT_GROUPS:
        changed = json.loads(json.dumps(payload))
        changed[group_name] = "WITHHELD_FOR_DIAGNOSTIC"
        perturbations.append(_perturbation_record(record, f"withhold:{group_name}", changed))
    field_locations: dict[str, tuple[str, str]] = {}
    for group_name, group_fields in BAF_PROMPT_GROUPS:
        for public_name, source_field in group_fields:
            field_locations[source_field] = (group_name, public_name)
            field_locations[public_name] = (group_name, public_name)
    for field in list(cited_fields)[:3]:
        if field not in field_locations:
            continue
        group_name, public_name = field_locations[field]
        changed = json.loads(json.dumps(payload))
        changed[group_name][public_name] = json.loads(
            json.dumps(reference_fields[group_name][public_name])
        )
        perturbations.append(_perturbation_record(record, f"reference:{field}", changed))
    return perturbations


def _perturbation_record(
    record: Mapping[str, Any], perturbation: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    messages = json.loads(json.dumps(record["decision_messages"]))
    messages[-1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return {
        "application_id": str(record["application_id"]),
        "perturbation": perturbation,
        "decision_messages": messages,
    }


def _rate_summary(
    labels: pd.Series,
    *,
    total_rows: int,
    base_rate: float,
    prior_strength: float,
) -> dict[str, Any]:
    count = len(labels)
    fraud_count = int(labels.astype(int).sum())
    raw_rate = fraud_count / count if count else 0.0
    smoothed = (fraud_count + prior_strength * base_rate) / (count + prior_strength)
    return {
        "count": count,
        "share": count / total_rows,
        "fraud_count": fraud_count,
        "raw_fraud_rate": raw_rate,
        "smoothed_fraud_rate": smoothed,
        "lift_vs_base": smoothed / base_rate if base_rate else None,
    }


def _missing_mask(field: str, values: pd.Series) -> pd.Series:
    if field in BAF_MINUS_ONE_IS_MISSING:
        return values.eq(-1)
    if field in BAF_NEGATIVE_IS_MISSING:
        return values.lt(0)
    return pd.Series(False, index=values.index)


def _compact_field_context(
    field: str, rendered: Any, profile: Mapping[str, Any]
) -> dict[str, Any]:
    field_profile = profile["fields"][field]
    common = {"v": _compact_value(rendered)}
    if field_profile["anonymized"]:
        common["anon"] = True
    if field_profile["kind"] == "categorical":
        key = _categorical_profile_key(field, rendered)
        if key not in field_profile["values"]:
            common.update(
                {
                    "n": 0,
                    "rate": _compact_number(profile["base_fraud_rate"]),
                    "lift": 1.0,
                    "status": "unseen_in_train",
                }
            )
            return common
        summary = field_profile["values"][key]
        common.update(
            {
                "n": summary["count"],
                "rate": _compact_number(summary["smoothed_fraud_rate"]),
                "lift": _compact_number(summary["lift_vs_base"]),
            }
        )
        return common
    if rendered == "MISSING":
        summary = field_profile["missing"]
        common["status"] = "missing"
        if summary is not None:
            common.update(
                {
                    "n": summary["count"],
                    "rate": _compact_number(summary["smoothed_fraud_rate"]),
                    "lift": _compact_number(summary["lift_vs_base"]),
                }
            )
        return common
    value = float(rendered)
    grid = np.asarray(field_profile["percentile_grid"], dtype=float)
    percentile = float(np.searchsorted(grid, value, side="right") / len(grid))
    bins = field_profile["bins"]
    bin_summary = next(
        (
            item
            for index, item in enumerate(bins)
            if (value >= item["lower"] or index == 0)
            and (value <= item["upper"] or index == len(bins) - 1)
        ),
        bins[-1],
    )
    common.update(
        {
            "pct": _compact_number(percentile),
            "rate": _compact_number(bin_summary["smoothed_fraud_rate"]),
            "lift": _compact_number(bin_summary["lift_vs_base"]),
        }
    )
    return common


def _compact_value(value: Any) -> Any:
    if isinstance(value, float):
        return _compact_number(value)
    return value


def _compact_number(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Diagnostic statistical context contains a non-finite number")
    return float(f"{number:.6g}")


def _categorical_profile_key(field: str, value: Any) -> str:
    if field not in BAF_BOOLEAN_FIELDS:
        return str(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true"}:
        return "True"
    if normalized in {"0", "0.0", "false"}:
        return "False"
    raise ValueError(f"Boolean BAF field {field} contains unsupported value {value!r}")
