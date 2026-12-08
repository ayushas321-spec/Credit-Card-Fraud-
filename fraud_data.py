"""Generate a small, reproducible synthetic transaction dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "amount",
    "transaction_hour",
    "distance_from_home_km",
    "merchant_risk_score",
    "transactions_last_24h",
    "is_international",
    "card_present",
]
TARGET_COLUMN = "is_fraud"


def generate_transactions(
    n_records: int = 3000,
    fraud_rate: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Return synthetic transactions with a specified fraud proportion."""
    if n_records < 2:
        raise ValueError("n_records must be at least 2")
    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be between 0 and 1")

    rng = np.random.default_rng(random_state)
    fraud_count = max(1, round(n_records * fraud_rate))
    legitimate_count = n_records - fraud_count

    labels = np.concatenate(
        (np.zeros(legitimate_count, dtype=int), np.ones(fraud_count, dtype=int))
    )

    amounts = np.concatenate(
        (
            rng.lognormal(mean=3.6, sigma=0.85, size=legitimate_count),
            rng.lognormal(mean=4.2, sigma=0.9, size=fraud_count),
        )
    )
    hours = np.concatenate(
        (
            rng.integers(6, 24, size=legitimate_count),
            rng.integers(0, 24, size=fraud_count),
        )
    )
    distances = np.concatenate(
        (
            rng.gamma(shape=1.5, scale=18, size=legitimate_count),
            rng.gamma(shape=2.2, scale=38, size=fraud_count),
        )
    )
    merchant_risk = np.concatenate(
        (
            rng.beta(a=2, b=6, size=legitimate_count),
            rng.beta(a=5, b=2, size=fraud_count),
        )
    )
    recent_transactions = np.concatenate(
        (
            rng.poisson(lam=2.0, size=legitimate_count),
            rng.poisson(lam=5.5, size=fraud_count),
        )
    )
    international = np.concatenate(
        (
            rng.binomial(n=1, p=0.04, size=legitimate_count),
            rng.binomial(n=1, p=0.42, size=fraud_count),
        )
    )
    card_present = np.concatenate(
        (
            rng.binomial(n=1, p=0.78, size=legitimate_count),
            rng.binomial(n=1, p=0.28, size=fraud_count),
        )
    )

    frame = pd.DataFrame(
        {
            "amount": np.clip(amounts, 1, 5000).round(2),
            "transaction_hour": hours.astype(int),
            "distance_from_home_km": np.clip(distances, 0, 1500).round(2),
            "merchant_risk_score": merchant_risk.round(4),
            "transactions_last_24h": recent_transactions.astype(int),
            "is_international": international.astype(int),
            "card_present": card_present.astype(int),
            TARGET_COLUMN: labels,
        }
    )

    return frame.iloc[rng.permutation(n_records)].reset_index(drop=True)
