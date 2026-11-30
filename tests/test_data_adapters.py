import pandas as pd
import pytest

from fraud_detection.data.adapters import (
    CANONICAL_COLUMNS,
    FRAUD_HANDBOOK_COLUMN_MAP,
    canonicalize_fraud_handbook,
    canonicalize_paysim,
)


def test_handbook_adapter_adds_declared_label_delay() -> None:
    source = pd.DataFrame(
        {
            "TRANSACTION_ID": [1, 2],
            "TX_DATETIME": ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"],
            "CUSTOMER_ID": [10, 11],
            "TERMINAL_ID": [20, 21],
            "TX_AMOUNT": [5.0, 8.0],
            "TX_FRAUD": [0, 1],
            "TX_FRAUD_SCENARIO": [0, 3],
        }
    )
    result = canonicalize_fraud_handbook(source, label_delay_days=30)
    delay = result["label_available_time"] - result["event_time"]
    assert delay.eq(pd.Timedelta(days=30)).all()
    assert result["transaction_id"].is_unique
    assert tuple(result.columns) == CANONICAL_COLUMNS
    assert "TX_FRAUD_SCENARIO" not in result.columns
    assert FRAUD_HANDBOOK_COLUMN_MAP["TX_DATETIME"] == "event_time"


def test_handbook_adapter_rejects_native_schema_drift() -> None:
    source = pd.DataFrame(
        {
            "TRANSACTION_ID": [1],
            "TX_DATETIME": ["2026-01-01T00:00:00Z"],
            "CUSTOMER_ID": [10],
            "TERMINAL_ID": [20],
            "TX_AMOUNT": [5.0],
        }
    )
    with pytest.raises(ValueError, match="TX_FRAUD"):
        canonicalize_fraud_handbook(source)


def test_paysim_requires_timezone_in_relative_origin() -> None:
    source = pd.DataFrame(
        {
            "step": [1],
            "type": ["TRANSFER"],
            "amount": [10.0],
            "nameOrig": ["a"],
            "nameDest": ["b"],
            "isFraud": [0],
        }
    )
    with pytest.raises(ValueError, match="timezone"):
        canonicalize_paysim(source, timeline_origin="2026-01-01")

