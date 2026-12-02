from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitFrames:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    first_embargo: pd.DataFrame
    second_embargo: pd.DataFrame


def _window_snapshot(
    events: deque[tuple[pd.Timestamp, float]],
    now: pd.Timestamp,
    window_hours: int,
) -> tuple[int, float, float]:
    cutoff = now - pd.Timedelta(hours=window_hours)
    relevant = [(timestamp, amount) for timestamp, amount in events if timestamp >= cutoff]
    if not relevant:
        return 0, 0.0, 0.0
    amounts = [amount for _, amount in relevant]
    return len(amounts), float(sum(amounts)), float(sum(amounts) / len(amounts))


def build_temporal_features(
    transactions: pd.DataFrame,
    customer_windows_hours: Iterable[int] = (1, 24, 168),
    terminal_windows_hours: Iterable[int] = (24,),
) -> pd.DataFrame:
    """Build strict-prior rolling features.

    The current transaction is added to state only after its feature row has been emitted.
    Labels are deliberately ignored by this function.
    """
    required = {
        "transaction_id",
        "event_time",
        "customer_id",
        "terminal_id",
        "amount",
        "country",
    }
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    frame = transactions.copy()
    frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
    frame = frame.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)

    customer_events: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(deque)
    terminal_events: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(deque)
    customer_last_time: dict[str, pd.Timestamp] = {}
    customer_last_country: dict[str, str] = {}
    records: list[dict[str, float | str | None]] = []

    max_customer_window = max(customer_windows_hours)
    max_terminal_window = max(terminal_windows_hours)

    event_columns = [
        "transaction_id",
        "event_time",
        "customer_id",
        "terminal_id",
        "amount",
        "country",
    ]
    for row in frame[event_columns].itertuples(index=False):
        now = row.event_time
        customer_history = customer_events[row.customer_id]
        terminal_history = terminal_events[row.terminal_id]

        customer_cutoff = now - pd.Timedelta(hours=max_customer_window)
        while customer_history and customer_history[0][0] < customer_cutoff:
            customer_history.popleft()

        terminal_cutoff = now - pd.Timedelta(hours=max_terminal_window)
        while terminal_history and terminal_history[0][0] < terminal_cutoff:
            terminal_history.popleft()

        features: dict[str, float | str | None] = {}
        for window in customer_windows_hours:
            count, total, mean = _window_snapshot(customer_history, now, window)
            features[f"customer_prior_count_{window}h"] = count
            features[f"customer_prior_amount_sum_{window}h"] = total
            features[f"customer_prior_amount_mean_{window}h"] = mean
        for window in terminal_windows_hours:
            count, total, mean = _window_snapshot(terminal_history, now, window)
            features[f"terminal_prior_count_{window}h"] = count
            features[f"terminal_prior_amount_sum_{window}h"] = total
            features[f"terminal_prior_amount_mean_{window}h"] = mean

        previous_time = customer_last_time.get(row.customer_id)
        features["customer_seconds_since_previous"] = (
            float((now - previous_time).total_seconds()) if previous_time is not None else np.nan
        )
        features["customer_prior_last_country"] = customer_last_country.get(row.customer_id)
        records.append(features)

        customer_history.append((now, float(row.amount)))
        terminal_history.append((now, float(row.amount)))
        customer_last_time[row.customer_id] = now
        customer_last_country[row.customer_id] = row.country

    feature_frame = pd.DataFrame.from_records(records)
    return pd.concat([frame, feature_frame], axis=1)


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.60,
    first_embargo_fraction: float = 0.05,
    validation_fraction: float = 0.15,
    second_embargo_fraction: float = 0.05,
    test_fraction: float = 0.15,
) -> SplitFrames:
    """Split sorted transactions into train/gap/validation/gap/test partitions."""
    fractions = [
        train_fraction,
        first_embargo_fraction,
        validation_fraction,
        second_embargo_fraction,
        test_fraction,
    ]
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"Split fractions must sum to 1.0; got {sum(fractions):.6f}")

    ordered = frame.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)
    boundaries = np.cumsum([0.0, *fractions]) * len(ordered)
    boundaries = boundaries.round().astype(int)
    slices = [ordered.iloc[boundaries[i] : boundaries[i + 1]].copy() for i in range(5)]
    return SplitFrames(
        train=slices[0],
        first_embargo=slices[1],
        validation=slices[2],
        second_embargo=slices[3],
        test=slices[4],
    )

