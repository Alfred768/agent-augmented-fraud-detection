import pandas as pd

from fraud_detection.features.temporal import build_temporal_features


def _transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "transaction_id": ["t1", "t2", "t3"],
            "event_time": pd.to_datetime(
                ["2025-01-01T10:00:00Z", "2025-01-01T10:30:00Z", "2025-01-02T12:00:00Z"]
            ),
            "customer_id": ["c1", "c1", "c1"],
            "terminal_id": ["m1", "m2", "m3"],
            "amount": [10.0, 20.0, 1_000.0],
            "country": ["US", "US", "GB"],
            "merchant_category": ["grocery", "grocery", "travel"],
            "channel": ["card_present", "card_present", "card_not_present"],
            "ieee_num_v1": [1.0, 2.0, 3.0],
        }
    )


def test_current_transaction_is_excluded_from_its_history() -> None:
    features = build_temporal_features(_transactions())
    assert features.loc[0, "customer_prior_count_1h"] == 0
    assert features.loc[1, "customer_prior_count_1h"] == 1
    assert features.loc[1, "customer_prior_amount_mean_1h"] == 10.0
    assert features["ieee_num_v1"].tolist() == [1.0, 2.0, 3.0]


def test_future_transaction_does_not_change_past_features() -> None:
    full = build_temporal_features(_transactions())
    prefix = build_temporal_features(_transactions().iloc[:2])
    columns = [column for column in full.columns if "prior" in column or "previous" in column]
    pd.testing.assert_frame_equal(
        full.loc[:1, columns].reset_index(drop=True),
        prefix.loc[:1, columns].reset_index(drop=True),
    )

