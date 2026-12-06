from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Any

import pandas as pd

from fraud_detection.serving.prompt import FraudPromptBuilder
from fraud_detection.serving.schemas import RiskDecisionRequest, TransactionEvent


def render_review_prompts(
    transactions: pd.DataFrame,
    routed_predictions: pd.DataFrame,
    *,
    prompt_builder: FraudPromptBuilder,
    history_size: int = 1000,
) -> list[dict[str, Any]]:
    """Render the same prompt package used by the online decision service.

    Outcomes remain top-level trainer/evaluator metadata. They never enter ``messages``.
    """
    return list(iter_review_prompts(
        transactions,
        routed_predictions,
        prompt_builder=prompt_builder,
        history_size=history_size,
    ))


def iter_review_prompts(
    transactions: pd.DataFrame,
    routed_predictions: pd.DataFrame,
    *,
    prompt_builder: FraudPromptBuilder,
    history_size: int = 1000,
) -> Iterator[dict[str, Any]]:
    """Yield review prompts in event order so large cohorts can be written incrementally."""
    raw = transactions.copy()
    raw["event_time"] = pd.to_datetime(raw["event_time"], utc=True)
    raw = raw.sort_values(["event_time", "transaction_id"])
    prediction_columns = [
        "transaction_id",
        "upstream_score",
        "route_action",
        "split",
        "customer_prior_count_1h",
        "customer_prior_count_24h",
        "customer_prior_amount_mean_24h",
        "customer_seconds_since_previous",
    ]
    available = [column for column in prediction_columns if column in routed_predictions.columns]
    joined = raw.merge(
        routed_predictions[available], on="transaction_id", how="left", validate="one_to_one"
    )

    histories: dict[str, deque[TransactionEvent]] = defaultdict(
        lambda: deque(maxlen=history_size)
    )
    for row in joined.itertuples(index=False):
        current = _event_from_row(row)
        # Source timestamps can tie. A same-time event is not strictly prior,
        # even when its transaction ID sorts before the current transaction.
        customer_history = [
            event for event in histories[current.customer_id]
            if event.event_time < current.event_time
        ]
        if getattr(row, "route_action", None) == "review":
            request = RiskDecisionRequest(
                request_id=f"offline-{current.transaction_id}",
                current_transaction=current,
                related_history=customer_history,
                upstream_metadata={
                    "upstream_score": float(row.upstream_score),
                    "upstream_action": str(row.route_action),
                },
            )
            package = prompt_builder.build(request)
            record = {
                    "transaction_id": current.transaction_id,
                    "messages": package.messages,
                    "amount": float(row.amount),
                    "event_time": current.event_time.isoformat(),
                    "upstream_score": float(row.upstream_score),
                    "split": getattr(row, "split", "unknown"),
                    "prompt_version": package.prompt_version,
                    "prompt_components": package.components,
                    "approximate_tokens": package.approximate_tokens,
                    "history_events": package.history_events,
                }
            if record["split"] != "test":
                record["ground_truth"] = int(row.is_fraud)
            yield record
        histories[current.customer_id].append(current)


def _event_from_row(row: Any) -> TransactionEvent:
    return TransactionEvent(
        transaction_id=str(row.transaction_id),
        event_time=row.event_time.to_pydatetime(),
        customer_id=str(row.customer_id),
        terminal_id=str(row.terminal_id),
        amount=float(row.amount),
        merchant_category=str(getattr(row, "merchant_category", "unknown")),
        channel=str(getattr(row, "channel", "unknown")),
        country=str(getattr(row, "country", "ZZ")),
        currency=str(getattr(row, "currency", "USD")),
        payment_method=_optional_string(getattr(row, "payment_method", None)),
        destination_id=_optional_string(getattr(row, "destination_id", None)),
        device_id=_optional_string(getattr(row, "device_id", None)),
    )


def _optional_string(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)

