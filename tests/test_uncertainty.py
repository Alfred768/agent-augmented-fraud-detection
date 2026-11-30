import pandas as pd

from fraud_detection.evaluation.uncertainty import (
    paired_group_bootstrap,
    summarize_bootstrap,
)


def test_paired_group_bootstrap_keeps_systems_in_each_replicate() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": ["a", "a", "b", "b"],
            "is_fraud": [1, 0, 1, 0],
            "amount": [100.0, 10.0, 50.0, 20.0],
            "base": [True, False, False, False],
            "challenger": [True, False, True, False],
        }
    )
    samples = paired_group_bootstrap(
        frame,
        decision_columns={"base": "base", "challenger": "challenger"},
        group_column="customer_id",
        n_replicates=10,
        seed=1,
    )
    assert len(samples) == 20
    assert samples.groupby("replicate")["system"].nunique().eq(2).all()
    summary = summarize_bootstrap(samples)
    assert set(summary["system"]) == {"base", "challenger"}

