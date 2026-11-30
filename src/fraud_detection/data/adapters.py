from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = (
    "transaction_id",
    "event_time",
    "customer_id",
    "terminal_id",
    "amount",
    "is_fraud",
    "label_available_time",
    "merchant_category",
    "channel",
    "country",
    "currency",
)

FRAUD_HANDBOOK_COLUMN_MAP = {
    "TRANSACTION_ID": "transaction_id",
    "TX_DATETIME": "event_time",
    "CUSTOMER_ID": "customer_id",
    "TERMINAL_ID": "terminal_id",
    "TX_AMOUNT": "amount",
    "TX_FRAUD": "is_fraud",
}


@dataclass(frozen=True)
class CanonicalizationReport:
    rows: int
    customers: int
    terminals: int
    fraud_count: int
    fraud_prevalence: float
    start: str
    end: str
    assumed_label_delay_days: int


def canonicalize_fraud_handbook(
    source: pd.DataFrame,
    *,
    label_delay_days: int = 30,
) -> pd.DataFrame:
    """Map Fraud Detection Handbook transaction data to the project contract.

    The public simulator exposes outcomes immediately. ``label_delay_days`` is therefore a
    declared project assumption, not source truth.
    """
    _require_columns(source, FRAUD_HANDBOOK_COLUMN_MAP)
    result = source.rename(columns=FRAUD_HANDBOOK_COLUMN_MAP)[
        list(FRAUD_HANDBOOK_COLUMN_MAP.values())
    ].copy()
    result["event_time"] = pd.to_datetime(result["event_time"], utc=True)
    result["label_available_time"] = result["event_time"] + pd.to_timedelta(
        label_delay_days, unit="D"
    )
    result["merchant_category"] = "simulated_terminal"
    result["channel"] = "simulated_card"
    result["country"] = "ZZ"
    result["currency"] = "SIM"
    return validate_canonical(result)


def canonicalize_paysim(
    source: pd.DataFrame,
    *,
    timeline_origin: str,
    label_delay_days: int = 30,
) -> pd.DataFrame:
    """Map PaySim rows to a relative but reproducible UTC event timeline."""
    required = {"step", "type", "amount", "nameOrig", "nameDest", "isFraud"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"PaySim source is missing columns: {sorted(missing)}")
    origin = pd.Timestamp(timeline_origin)
    if origin.tzinfo is None:
        raise ValueError("timeline_origin must include an explicit timezone")
    origin = origin.tz_convert("UTC")
    result = pd.DataFrame(
        {
            "transaction_id": [f"paysim_{index}" for index in source.index],
            "event_time": origin + pd.to_timedelta(source["step"].astype(int), unit="h"),
            "customer_id": source["nameOrig"].astype(str),
            "terminal_id": source["nameDest"].astype(str),
            "amount": source["amount"].astype(float),
            "is_fraud": source["isFraud"].astype(int),
            "merchant_category": source["type"].astype(str),
            "channel": "mobile_money",
            "country": "ZZ",
            "currency": "SIM",
        }
    )
    result["label_available_time"] = result["event_time"] + pd.to_timedelta(
        label_delay_days, unit="D"
    )
    return validate_canonical(result)


def validate_canonical(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(CANONICAL_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Canonical data is missing columns: {sorted(missing)}")
    result = frame.copy()
    if result["transaction_id"].isna().any() or not result["transaction_id"].is_unique:
        raise ValueError("transaction_id must be present and unique")
    for column in ("event_time", "label_available_time"):
        result[column] = pd.to_datetime(result[column], utc=True, errors="raise")
    if (result["label_available_time"] < result["event_time"]).any():
        raise ValueError("label_available_time cannot precede event_time")
    if result["amount"].isna().any() or (result["amount"] < 0).any():
        raise ValueError("amount must be present and non-negative")
    labels = set(result["is_fraud"].dropna().astype(int).unique())
    if not labels <= {0, 1} or result["is_fraud"].isna().any():
        raise ValueError("is_fraud must be a present binary label")
    for column in ("customer_id", "terminal_id"):
        if result[column].isna().any():
            raise ValueError(f"{column} must be present")
        result[column] = result[column].astype(str)
    result["transaction_id"] = result["transaction_id"].astype(str)
    result["is_fraud"] = result["is_fraud"].astype(np.int8)
    return result.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)


def canonicalization_report(
    frame: pd.DataFrame, *, label_delay_days: int
) -> CanonicalizationReport:
    return CanonicalizationReport(
        rows=len(frame),
        customers=int(frame["customer_id"].nunique()),
        terminals=int(frame["terminal_id"].nunique()),
        fraud_count=int(frame["is_fraud"].sum()),
        fraud_prevalence=float(frame["is_fraud"].mean()),
        start=pd.Timestamp(frame["event_time"].min()).isoformat(),
        end=pd.Timestamp(frame["event_time"].max()).isoformat(),
        assumed_label_delay_days=label_delay_days,
    )


def _require_columns(frame: pd.DataFrame, mapping: dict[str, str]) -> None:
    missing = set(mapping) - set(frame.columns)
    if missing:
        raise ValueError(f"Source is missing columns: {sorted(missing)}")

