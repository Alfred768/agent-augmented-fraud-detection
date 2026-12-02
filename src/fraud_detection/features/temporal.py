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
    count = 0
    total = 0.0
    for timestamp, amount in reversed(events):
        if timestamp < cutoff:
            break
        count += 1
        total += amount
    if not count:
        return 0, 0.0, 0.0
    return count, float(total), float(total / count)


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

    frame = transactions.copy(deep=False)
    if not isinstance(frame["event_time"].dtype, pd.DatetimeTZDtype):
        frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True)
    if not frame["event_time"].is_monotonic_increasing:
        frame = frame.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)
    elif not isinstance(frame.index, pd.RangeIndex) or frame.index.start != 0:
        frame = frame.reset_index(drop=True)

    customer_events: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(deque)
    terminal_events: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(deque)
    customer_last_time: dict[str, pd.Timestamp] = {}
    customer_last_country: dict[str, str] = {}
    customer_windows_hours = tuple(customer_windows_hours)
    terminal_windows_hours = tuple(terminal_windows_hours)
    max_customer_window = max(customer_windows_hours)
    max_terminal_window = max(terminal_windows_hours)
    row_count = len(frame)
    feature_values: dict[str, np.ndarray] = {}
    for window in customer_windows_hours:
        feature_values[f"customer_prior_count_{window}h"] = np.zeros(
            row_count, dtype=np.int32
        )
        feature_values[f"customer_prior_amount_sum_{window}h"] = np.zeros(
            row_count, dtype=np.float32
        )
        feature_values[f"customer_prior_amount_mean_{window}h"] = np.zeros(
            row_count, dtype=np.float32
        )
    for window in terminal_windows_hours:
        feature_values[f"terminal_prior_count_{window}h"] = np.zeros(
            row_count, dtype=np.int32
        )
        feature_values[f"terminal_prior_amount_sum_{window}h"] = np.zeros(
            row_count, dtype=np.float32
        )
        feature_values[f"terminal_prior_amount_mean_{window}h"] = np.zeros(
            row_count, dtype=np.float32
        )
    feature_values["customer_seconds_since_previous"] = np.full(
        row_count, np.nan, dtype=np.float32
    )
    prior_countries = np.empty(row_count, dtype=object)
    prior_countries[:] = None

    event_columns = [
        "transaction_id",
        "event_time",
        "customer_id",
        "terminal_id",
        "amount",
        "country",
    ]
    for position, row in enumerate(frame[event_columns].itertuples(index=False)):
        now = row.event_time
        customer_history = customer_events[row.customer_id]
        terminal_history = terminal_events[row.terminal_id]

        customer_cutoff = now - pd.Timedelta(hours=max_customer_window)
        while customer_history and customer_history[0][0] < customer_cutoff:
            customer_history.popleft()

        terminal_cutoff = now - pd.Timedelta(hours=max_terminal_window)
        while terminal_history and terminal_history[0][0] < terminal_cutoff:
            terminal_history.popleft()

        for window in customer_windows_hours:
            count, total, mean = _window_snapshot(customer_history, now, window)
            feature_values[f"customer_prior_count_{window}h"][position] = count
            feature_values[f"customer_prior_amount_sum_{window}h"][position] = total
            feature_values[f"customer_prior_amount_mean_{window}h"][position] = mean
        for window in terminal_windows_hours:
            count, total, mean = _window_snapshot(terminal_history, now, window)
            feature_values[f"terminal_prior_count_{window}h"][position] = count
            feature_values[f"terminal_prior_amount_sum_{window}h"][position] = total
            feature_values[f"terminal_prior_amount_mean_{window}h"][position] = mean

        previous_time = customer_last_time.get(row.customer_id)
        if previous_time is not None:
            feature_values["customer_seconds_since_previous"][position] = float(
                (now - previous_time).total_seconds()
            )
        prior_countries[position] = customer_last_country.get(row.customer_id)

        customer_history.append((now, float(row.amount)))
        terminal_history.append((now, float(row.amount)))
        customer_last_time[row.customer_id] = now
        customer_last_country[row.customer_id] = row.country

    feature_values["customer_prior_last_country"] = prior_countries
    feature_frame = pd.DataFrame(feature_values)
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

    ordered = frame
    if not frame["event_time"].is_monotonic_increasing:
        ordered = frame.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)
    boundaries = np.cumsum([0.0, *fractions]) * len(ordered)
    boundaries = boundaries.round().astype(int)
    slices = [ordered.iloc[boundaries[i] : boundaries[i + 1]] for i in range(5)]
    return SplitFrames(
        train=slices[0],
        first_embargo=slices[1],
        validation=slices[2],
        second_embargo=slices[3],
        test=slices[4],
    )

