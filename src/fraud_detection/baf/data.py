from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

BAF_TARGET_COLUMN = "fraud_bool"
BAF_TIME_COLUMN = "month"
BAF_CONSTANT_COLUMNS = ("device_fraud_count",)

BAF_NUMERIC_FEATURES = (
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "bank_months_count",
    "proposed_credit_limit",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
)

BAF_CATEGORICAL_FEATURES = (
    "payment_type",
    "employment_status",
    "email_is_free",
    "housing_status",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "source",
    "device_os",
    "keep_alive_session",
)

BAF_MODEL_FEATURES = (*BAF_NUMERIC_FEATURES, *BAF_CATEGORICAL_FEATURES)
BAF_REQUIRED_COLUMNS = {
    BAF_TARGET_COLUMN,
    BAF_TIME_COLUMN,
    *BAF_MODEL_FEATURES,
    *BAF_CONSTANT_COLUMNS,
}


@dataclass(frozen=True)
class BafCanonicalizationReport:
    rows: int
    columns: int
    fraud_rows: int
    fraud_prevalence: float
    first_month: int
    last_month: int
    dropped_constant_columns: tuple[str, ...]


def canonicalize_baf(source: pd.DataFrame) -> pd.DataFrame:
    """Create the BAF application contract without inventing transaction semantics.

    ``month`` remains an experiment partition and is not a model feature. The constant
    ``device_fraud_count`` column is retained only long enough to verify that the public
    Base dataset still matches its documented shape, then removed from decision evidence.
    Source sentinel values are preserved for the tabular model; the prompt renderer owns
    their explicit human-readable representation.
    """
    frame = source.copy()
    unnamed = [column for column in frame.columns if str(column).startswith("Unnamed:")]
    source_ids: pd.Series | None = None
    if len(unnamed) > 1:
        raise ValueError(f"BAF source has multiple unnamed index columns: {unnamed}")
    if unnamed:
        source_ids = frame.pop(unnamed[0])
    missing = BAF_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"BAF source is missing columns: {sorted(missing)}")
    extras = set(frame.columns) - BAF_REQUIRED_COLUMNS
    if extras:
        raise ValueError(f"BAF source has unexpected columns: {sorted(extras)}")

    if source_ids is None:
        source_ids = pd.Series(frame.index, index=frame.index)
    if source_ids.isna().any() or not source_ids.is_unique:
        raise ValueError("BAF source row identifier must be present and unique")

    constant = frame["device_fraud_count"]
    if (
        constant.isna().any()
        or constant.nunique(dropna=False) != 1
        or float(constant.iloc[0]) != 0.0
    ):
        raise ValueError(
            "BAF Base device_fraud_count is expected to be constant zero; "
            "this may be a different suite variant or schema revision"
        )

    result = pd.DataFrame(
        {
            "application_id": source_ids.map(lambda value: f"baf_base_{value}"),
            "application_month": pd.to_numeric(frame[BAF_TIME_COLUMN], errors="raise"),
            "is_fraud": pd.to_numeric(frame[BAF_TARGET_COLUMN], errors="raise"),
        },
        index=frame.index,
    )
    for column in BAF_MODEL_FEATURES:
        result[column] = frame[column]
    return validate_baf(result)


def validate_baf(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"application_id", "application_month", "is_fraud", *BAF_MODEL_FEATURES}
    if missing := required - set(frame.columns):
        raise ValueError(f"Canonical BAF data is missing columns: {sorted(missing)}")
    result = frame[["application_id", "application_month", "is_fraud", *BAF_MODEL_FEATURES]].copy()
    result["application_id"] = result["application_id"].astype(str)
    if result["application_id"].str.len().eq(0).any() or not result["application_id"].is_unique:
        raise ValueError("application_id must be non-empty and unique")
    result["application_month"] = pd.to_numeric(result["application_month"], errors="raise").astype(
        np.int8
    )
    months = set(result["application_month"].unique())
    if not months or not months <= set(range(8)):
        raise ValueError(f"application_month must be within 0..7, observed: {sorted(months)}")
    result["is_fraud"] = pd.to_numeric(result["is_fraud"], errors="raise").astype(np.int8)
    if set(result["is_fraud"].unique()) != {0, 1}:
        raise ValueError("is_fraud must contain both binary classes")
    for column in BAF_NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="raise")
        if not np.isfinite(result[column].to_numpy(dtype=float)).all():
            raise ValueError(f"BAF numeric feature {column} contains NaN or infinity")
    for column in BAF_CATEGORICAL_FEATURES:
        if result[column].isna().any():
            raise ValueError(f"BAF categorical feature {column} contains null values")
        result[column] = result[column].astype(str)
    return result.sort_values(["application_month", "application_id"]).reset_index(drop=True)


def baf_report(frame: pd.DataFrame) -> BafCanonicalizationReport:
    checked = validate_baf(frame)
    return BafCanonicalizationReport(
        rows=len(checked),
        columns=len(checked.columns),
        fraud_rows=int(checked["is_fraud"].sum()),
        fraud_prevalence=float(checked["is_fraud"].mean()),
        first_month=int(checked["application_month"].min()),
        last_month=int(checked["application_month"].max()),
        dropped_constant_columns=BAF_CONSTANT_COLUMNS,
    )


def baf_feature_schema() -> dict[str, Any]:
    return {
        "numeric": list(BAF_NUMERIC_FEATURES),
        "categorical": list(BAF_CATEGORICAL_FEATURES),
        "excluded": [BAF_TARGET_COLUMN, BAF_TIME_COLUMN, *BAF_CONSTANT_COLUMNS],
    }
