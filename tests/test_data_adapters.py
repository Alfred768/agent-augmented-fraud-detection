import warnings
from pathlib import Path

import pandas as pd
import pytest
import yaml

from fraud_detection.data.adapters import (
    CANONICAL_COLUMNS,
    FRAUD_HANDBOOK_COLUMN_MAP,
    canonicalize_fraud_handbook,
    canonicalize_ieee_cis,
    canonicalize_paysim,
    ieee_cis_feature_name,
)
from fraud_detection.data.integrity import git_blob_sha1, verify_git_blob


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


def test_git_blob_verification_matches_git_object_format(tmp_path) -> None:
    source = tmp_path / "example.pkl"
    source.write_bytes(b"trusted pinned bytes")
    expected = "fbd9d3c90b8478ff287e25c551c6c7aa83ebfa49"
    assert git_blob_sha1(source) == expected
    verify_git_blob(
        source,
        expected_sha1=expected,
        expected_bytes=len(b"trusted pinned bytes"),
    )


def test_git_blob_verification_rejects_cached_mutation(tmp_path) -> None:
    source = tmp_path / "example.pkl"
    source.write_bytes(b"original")
    expected = git_blob_sha1(source)
    source.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="Git blob mismatch"):
        verify_git_blob(source, expected_sha1=expected, expected_bytes=len(b"mutated"))


def test_ieee_cis_dataset_contract_records_real_but_anonymized_source() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (project_root / "configs/datasets/ieee_cis.yaml").read_text(encoding="utf-8")
    )
    source = config["source"]
    assert source["kind"] == "anonymized_real_world_ecommerce_transactions"
    assert source["contains_real_transactions"] is True
    assert source["license"] == "subject_to_kaggle_competition_rules"
    assert source["unlabeled_files"]["test_transaction.csv"]["rows"] == 506_691
    assert source["unlabeled_files"]["test_identity.csv"]["rows"] == 141_907
    assert source["unlabeled_files"]["test_identity.csv"]["bytes"] == 25_797_161
    assert source["unlabeled_files"]["test_transaction.csv"]["sha256"] == (
        "2a8e51f1d335a86025d2b7f45beb9b78d0ab1edd726ef531d8b71a8a0065c011"
    )
    assert source["unlabeled_files"]["test_identity.csv"]["sha256"] == (
        "3e5978cb13ca5e72f52babc4349ae0125e14b87ca8bfabe952ab67bb4ff1e10b"
    )
    feature_contract = config["canonicalization"]["decision_time_features"]
    assert feature_contract["numeric_ranges"]["V"] == [1, 339]
    assert "DeviceInfo" not in feature_contract["categorical_explicit"]


def test_ieee_cis_adapter_builds_hashed_proxies_and_relative_timeline() -> None:
    source = pd.DataFrame(
        {
            "TransactionID": [1001, 1002],
            "isFraud": [0, 1],
            "TransactionDT": [86400, 90000],
            "TransactionAmt": [12.5, 999.0],
            "ProductCD": ["W", "C"],
            "card1": [1111, 2222],
            "card2": [100, None],
            "card3": [150, 150],
            "card4": ["visa", "mastercard"],
            "card5": [226, 166],
            "card6": ["debit", "credit"],
            "addr1": [315, 325],
            "addr2": [87, 87],
            "P_emaildomain": ["example.com", None],
            "R_emaildomain": [None, "receiver.test"],
            "DeviceType": ["desktop", None],
            "C1": [1.0, None],
            "M1": ["T", "F"],
        }
    )
    result = canonicalize_ieee_cis(
        source,
        timeline_origin="2018-01-01T00:00:00Z",
        label_delay_days=30,
        numeric_feature_columns=("C1",),
        categorical_feature_columns=("M1",),
    )
    assert tuple(result.columns[: len(CANONICAL_COLUMNS)]) == CANONICAL_COLUMNS
    assert result["customer_id"].str.startswith("card_").all()
    assert result["terminal_id"].str.startswith("destination_").all()
    assert result["event_time"].min() == pd.Timestamp("2018-01-02T00:00:00Z")
    assert result["currency"].eq("UNDISCLOSED").all()
    assert result["is_fraud"].tolist() == [0, 1]
    assert result["ieee_num_c1"].dtype == "float32"
    assert result["ieee_cat_m1"].tolist() == ["T", "F"]
    assert ieee_cis_feature_name("P_emaildomain", kind="categorical") == (
        "ieee_cat_p_emaildomain"
    )


def test_ieee_cis_adapter_adds_wide_features_without_fragmentation_warning() -> None:
    numeric_columns = tuple(f"V{index}" for index in range(1, 151))
    source_values = {
        "TransactionID": [1001, 1002],
        "isFraud": [0, 1],
        "TransactionDT": [0, 1],
        "TransactionAmt": [12.5, 99.0],
        "ProductCD": ["W", "C"],
        "card1": [1111, 2222],
        "card2": [100, 200],
        "card3": [150, 150],
        "card4": ["visa", "mastercard"],
        "card5": [226, 166],
        "card6": ["debit", "credit"],
        "addr1": [315, 325],
        "addr2": [87, 87],
        "P_emaildomain": ["example.com", "example.net"],
        "R_emaildomain": ["receiver.test", "receiver.test"],
        "DeviceType": ["desktop", "mobile"],
        **{column: [1.0, 2.0] for column in numeric_columns},
    }
    source = pd.DataFrame(source_values)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pd.errors.PerformanceWarning)
        result = canonicalize_ieee_cis(
            source,
            timeline_origin="2018-01-01T00:00:00Z",
            numeric_feature_columns=numeric_columns,
        )

    fragmentation_warnings = [
        item for item in caught if issubclass(item.category, pd.errors.PerformanceWarning)
    ]
    assert fragmentation_warnings == []
    assert len(result.filter(regex=r"^ieee_num_").columns) == len(numeric_columns)

