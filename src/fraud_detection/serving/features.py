from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraud_detection.models.traditional import DEFAULT_FEATURES
from fraud_detection.serving.schemas import RiskDecisionRequest, TransactionEvent


@dataclass(frozen=True)
class PreparedEvidence:
    """One immutable evidence snapshot reused by rules, ML, routing, and the LLM prompt."""

    current_transaction: TransactionEvent
    related_history: tuple[TransactionEvent, ...]
    customer_history: tuple[TransactionEvent, ...]
    features: pd.DataFrame
    historical_summary: dict[str, float | int | str | bool | None]
    evidence_source: str
    evidence_version: str | None


def _window_stats(
    history: Iterable[TransactionEvent],
    now: pd.Timestamp,
    hours: int,
) -> tuple[int, float, float]:
    cutoff = now - pd.Timedelta(hours=hours)
    amounts = [item.amount for item in history if pd.Timestamp(item.event_time) >= cutoff]
    if not amounts:
        return 0, 0.0, 0.0
    return len(amounts), float(sum(amounts)), float(sum(amounts) / len(amounts))


def prepare_online_evidence(
    current: TransactionEvent,
    history: Iterable[TransactionEvent],
    *,
    evidence_source: str,
    evidence_version: str | None = None,
) -> PreparedEvidence:
    """Prepare a single point-in-time snapshot without recomputing it downstream.

    This mirrors the starter offline feature definitions. A production deployment should run an
    offline/online parity job on replayed events before every feature release.
    """
    now = pd.Timestamp(current.event_time)
    ordered_history = tuple(
        sorted(
            (
                item
                for item in history
                if item.event_time < current.event_time
                and item.transaction_id != current.transaction_id
            ),
            key=lambda item: (item.event_time, item.transaction_id),
        )
    )
    customer_history = tuple(
        item for item in ordered_history if item.customer_id == current.customer_id
    )
    terminal_history = tuple(
        item for item in ordered_history if item.terminal_id == current.terminal_id
    )

    values: dict[str, float | int | str | None] = {
        "amount": current.amount,
        "event_hour": now.hour,
        "merchant_category": current.merchant_category,
        "channel": current.channel,
        "country": current.country,
        "customer_prior_last_country": (
            customer_history[-1].country if customer_history else None
        ),
        "customer_seconds_since_previous": (
            float((now - pd.Timestamp(customer_history[-1].event_time)).total_seconds())
            if customer_history
            else np.nan
        ),
    }
    for window in (1, 24, 168):
        count, total, mean = _window_stats(customer_history, now, window)
        values[f"customer_prior_count_{window}h"] = count
        values[f"customer_prior_amount_sum_{window}h"] = total
        values[f"customer_prior_amount_mean_{window}h"] = mean
    count, total, mean = _window_stats(terminal_history, now, 24)
    values["terminal_prior_count_24h"] = count
    values["terminal_prior_amount_sum_24h"] = total
    values["terminal_prior_amount_mean_24h"] = mean
    features = pd.DataFrame([{name: values[name] for name in DEFAULT_FEATURES.all}])
    summary = _summarize_features(features.iloc[0])
    return PreparedEvidence(
        current_transaction=current,
        related_history=ordered_history,
        customer_history=customer_history,
        features=features,
        historical_summary=summary,
        evidence_source=evidence_source,
        evidence_version=evidence_version,
    )


def _summarize_features(
    features: pd.Series,
) -> dict[str, float | int | str | bool | None]:
    return {
        "prior_count_1h": int(features["customer_prior_count_1h"]),
        "prior_count_24h": int(features["customer_prior_count_24h"]),
        "prior_count_7d": int(features["customer_prior_count_168h"]),
        "prior_amount_sum_24h": float(features["customer_prior_amount_sum_24h"]),
        "prior_amount_mean_24h": float(features["customer_prior_amount_mean_24h"]),
        "prior_amount_mean_7d": float(features["customer_prior_amount_mean_168h"]),
        "seconds_since_previous": (
            None
            if pd.isna(features["customer_seconds_since_previous"])
            else float(features["customer_seconds_since_previous"])
        ),
        "previous_country": features["customer_prior_last_country"],
        "country_changed": bool(
            features["customer_prior_last_country"] is not None
            and features["customer_prior_last_country"] != features["country"]
        ),
    }


def assemble_online_features(request: RiskDecisionRequest) -> pd.DataFrame:
    """Compatibility helper for offline code; online serving uses one prepared snapshot."""
    return prepare_online_evidence(
        request.current_transaction,
        request.related_history,
        evidence_source="request_debug",
        evidence_version="request-v1",
    ).features


def summarize_history(request: RiskDecisionRequest) -> dict[str, Any]:
    """Compatibility helper for offline code; avoid calling after feature assembly."""
    return prepare_online_evidence(
        request.current_transaction,
        request.related_history,
        evidence_source="request_debug",
        evidence_version="request-v1",
    ).historical_summary

