from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detection.baf.data import BAF_CATEGORICAL_FEATURES, BAF_NUMERIC_FEATURES
from fraud_detection.models.traditional import FeatureColumns

BAF_ENGINEERED_NUMERIC_FEATURES = (
    "application_month_index",
    "missing_feature_count",
    "previous_address_missing",
    "current_address_missing",
    "bank_tenure_missing",
    "session_length_missing",
    "device_emails_missing",
    "intended_balance_missing",
    "phone_valid_count",
    "address_tenure_total_months",
    "bank_tenure_to_age_months",
    "address_tenure_to_age_months",
    "velocity_6h_to_24h",
    "velocity_24h_to_4w",
    "velocity_6h_relative_change",
    "velocity_24h_relative_change",
    "branch_to_zip_application_ratio",
    "dob_email_to_zip_application_ratio",
    "device_to_dob_email_ratio",
    "credit_limit_per_income_rank",
    "intended_balance_to_credit_limit",
)

BAF_ENGINEERED_CATEGORICAL_FEATURES = (
    "employment_housing_cross",
    "source_device_cross",
    "contact_pattern",
    "request_context_cross",
)

BAF_RAW_FEATURE_COLUMNS = FeatureColumns(
    numeric=BAF_NUMERIC_FEATURES,
    categorical=BAF_CATEGORICAL_FEATURES,
)

BAF_ENGINEERED_FEATURE_COLUMNS = FeatureColumns(
    numeric=(*BAF_NUMERIC_FEATURES, *BAF_ENGINEERED_NUMERIC_FEATURES),
    categorical=(*BAF_CATEGORICAL_FEATURES, *BAF_ENGINEERED_CATEGORICAL_FEATURES),
)


def engineer_baf_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic, row-local BAF features available at application time.

    The transformation never reads labels or aggregates across applications. Raw
    sentinel-bearing columns remain available; explicit indicators and ratios use
    missing-aware cleaned views so LightGBM can distinguish absence from a real zero.
    """
    result = frame.copy()

    previous_address = _nonnegative(result["prev_address_months_count"])
    current_address = _nonnegative(result["current_address_months_count"])
    bank_tenure = _nonnegative(result["bank_months_count"])
    session_length = _nonnegative(result["session_length_in_minutes"])
    device_emails = _nonnegative(result["device_distinct_emails_8w"])
    intended_balance = _nonnegative(result["intended_balcon_amount"])

    missing_views = {
        "previous_address_missing": previous_address,
        "current_address_missing": current_address,
        "bank_tenure_missing": bank_tenure,
        "session_length_missing": session_length,
        "device_emails_missing": device_emails,
        "intended_balance_missing": intended_balance,
    }
    result["application_month_index"] = result["application_month"].astype(np.float32)
    for name, values in missing_views.items():
        result[name] = values.isna().astype(np.int8)
    result["missing_feature_count"] = result[list(missing_views)].sum(axis=1).astype(np.int8)

    home_valid = pd.to_numeric(result["phone_home_valid"], errors="raise").astype(np.int8)
    mobile_valid = pd.to_numeric(result["phone_mobile_valid"], errors="raise").astype(np.int8)
    result["phone_valid_count"] = (home_valid + mobile_valid).astype(np.int8)

    result["address_tenure_total_months"] = previous_address.fillna(0) + current_address.fillna(0)
    age_months = result["customer_age"].astype(float).clip(lower=0) * 12.0
    result["bank_tenure_to_age_months"] = _safe_ratio(bank_tenure, age_months)
    result["address_tenure_to_age_months"] = _safe_ratio(
        result["address_tenure_total_months"], age_months
    )

    velocity_6h = result["velocity_6h"].astype(float).clip(lower=0)
    velocity_24h = result["velocity_24h"].astype(float).clip(lower=0)
    velocity_4w = result["velocity_4w"].astype(float).clip(lower=0)
    result["velocity_6h_to_24h"] = _safe_ratio(velocity_6h, velocity_24h)
    result["velocity_24h_to_4w"] = _safe_ratio(velocity_24h, velocity_4w)
    result["velocity_6h_relative_change"] = _safe_ratio(
        velocity_6h - velocity_24h, velocity_24h.abs()
    )
    result["velocity_24h_relative_change"] = _safe_ratio(
        velocity_24h - velocity_4w, velocity_4w.abs()
    )

    result["branch_to_zip_application_ratio"] = _safe_ratio(
        result["bank_branch_count_8w"].astype(float),
        result["zip_count_4w"].astype(float),
    )
    result["dob_email_to_zip_application_ratio"] = _safe_ratio(
        result["date_of_birth_distinct_emails_4w"].astype(float),
        result["zip_count_4w"].astype(float),
    )
    result["device_to_dob_email_ratio"] = _safe_ratio(
        device_emails,
        result["date_of_birth_distinct_emails_4w"].astype(float) + 1.0,
    )

    income_rank = result["income"].astype(float).clip(lower=0)
    result["credit_limit_per_income_rank"] = _safe_ratio(
        result["proposed_credit_limit"].astype(float),
        income_rank + 0.05,
    )
    result["intended_balance_to_credit_limit"] = _safe_ratio(
        intended_balance,
        result["proposed_credit_limit"].astype(float),
    )

    result["employment_housing_cross"] = _cross(
        result["employment_status"], result["housing_status"]
    )
    result["source_device_cross"] = _cross(result["source"], result["device_os"])
    result["contact_pattern"] = (
        result["email_is_free"].astype(str)
        + "|"
        + result["phone_home_valid"].astype(str)
        + "|"
        + result["phone_mobile_valid"].astype(str)
    )
    result["request_context_cross"] = (
        result["foreign_request"].astype(str)
        + "|"
        + result["source"].astype(str)
        + "|"
        + result["device_os"].astype(str)
    )
    return result


def _nonnegative(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise").astype(float)
    return numeric.where(numeric >= 0)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator_values = denominator.astype(float).where(denominator.astype(float).abs() > 1e-9)
    return (numerator.astype(float) / denominator_values).replace([np.inf, -np.inf], np.nan)


def _cross(left: pd.Series, right: pd.Series) -> pd.Series:
    return left.astype(str) + "|" + right.astype(str)
