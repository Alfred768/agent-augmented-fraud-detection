from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_detection.features.temporal import build_temporal_features


@dataclass(frozen=True)
class SimulationConfig:
    n_transactions: int = 30_000
    n_customers: int = 800
    n_terminals: int = 250
    n_days: int = 90
    seed: int = 42


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def simulate_transactions(config: SimulationConfig) -> pd.DataFrame:
    """Create a small chronological fraud dataset for pipeline testing.

    The generator intentionally contains time, entity, amount, velocity, and novelty signals. It is
    not intended to model any real payment network and must not be used as a publishable benchmark.
    """
    rng = np.random.default_rng(config.seed)
    start = pd.Timestamp("2025-01-01", tz="UTC")
    seconds = np.sort(
        rng.integers(0, config.n_days * 24 * 60 * 60, size=config.n_transactions)
    )
    event_time = start + pd.to_timedelta(seconds, unit="s")

    customer_probs = rng.dirichlet(np.full(config.n_customers, 1.5))
    terminal_probs = rng.dirichlet(np.full(config.n_terminals, 1.3))
    customer_index = rng.choice(config.n_customers, config.n_transactions, p=customer_probs)
    terminal_index = rng.choice(config.n_terminals, config.n_transactions, p=terminal_probs)

    customer_amount_scale = rng.lognormal(4.0, 0.45, size=config.n_customers)
    amount = rng.lognormal(
        np.log(customer_amount_scale[customer_index] + 1.0), 0.8
    ).clip(1.0, 5_000.0)

    channels = np.array(["card_present", "card_not_present", "bank_transfer"])
    categories = np.array(
        ["grocery", "travel", "electronics", "entertainment", "services", "crypto"]
    )
    countries = np.array(["US", "CA", "GB", "DE", "SG"])

    usual_country = rng.integers(0, len(countries), size=config.n_customers)
    country_index = usual_country[customer_index].copy()
    unusual_country = rng.random(config.n_transactions) < 0.07
    country_index[unusual_country] = rng.integers(0, len(countries), unusual_country.sum())

    frame = pd.DataFrame(
        {
            "transaction_id": [f"tx-{index:08d}" for index in range(config.n_transactions)],
            "event_time": event_time,
            "customer_id": [f"customer-{value:05d}" for value in customer_index],
            "terminal_id": [f"terminal-{value:04d}" for value in terminal_index],
            "amount": amount.round(2),
            "merchant_category": rng.choice(
                categories,
                config.n_transactions,
                p=[0.30, 0.10, 0.12, 0.18, 0.20, 0.10],
            ),
            "channel": rng.choice(
                channels, config.n_transactions, p=[0.48, 0.42, 0.10]
            ),
            "country": countries[country_index],
            "currency": "USD",
        }
    )

    historical = build_temporal_features(frame)
    hour = historical["event_time"].dt.hour.to_numpy()
    campaign_day = (historical["event_time"] - start).dt.total_seconds().to_numpy() / 86_400
    campaign = ((campaign_day >= 45) & (campaign_day <= 53)).astype(float)
    new_country = (
        historical["country"] != historical["customer_prior_last_country"].fillna("__first__")
    ).astype(float)
    amount_ratio = (
        historical["amount"]
        / historical["customer_prior_amount_mean_168h"].replace(0, np.nan)
    ).fillna(1.0)

    logit = (
        -6.6
        + 0.75 * historical["channel"].eq("card_not_present").to_numpy()
        + 0.55 * ((hour <= 5) | (hour >= 23))
        + 0.85 * np.clip(amount_ratio.to_numpy() - 1.0, 0.0, 5.0)
        + 0.45 * np.clip(historical["customer_prior_count_1h"].to_numpy() - 2.0, 0.0, 5.0)
        + 0.75 * new_country.to_numpy()
        + 1.0 * campaign
    )
    probability = np.clip(_sigmoid(logit), 0.0002, 0.85)
    is_fraud = rng.binomial(1, probability)

    label_delay_hours = rng.integers(24, 24 * 8, size=config.n_transactions)
    frame["is_fraud"] = is_fraud.astype(int)
    frame["label_available_time"] = frame["event_time"] + pd.to_timedelta(
        label_delay_hours, unit="h"
    )
    return frame.sort_values(["event_time", "transaction_id"]).reset_index(drop=True)

