"""Synthetic credit-card transaction generator.

Produces a labelled dataset whose fraud signal is *learnable but noisy* — the
same trade-off you get with real card data. Fraud is correlated with (but never
perfectly determined by) high amount-to-average ratios, unusual hours, foreign
merchants, card-not-present channels, geographic improbability, and velocity
spikes. Legitimate transactions occasionally exhibit these traits too, so no
single rule separates the classes.

The columns emitted here are the *canonical raw schema* shared by the whole
system: the ML feature pipeline (`ml/features.py`) and the API request schema
(`backend/app/schemas.py`) both consume exactly these fields.

Usage:
    python data/generate_data.py --rows 200000 --fraud-rate 0.017 \
        --out data/transactions.csv --seed 42
"""
from __future__ import annotations

import argparse
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Canonical raw schema — keep in sync with ml/features.RAW_COLUMNS.
MERCHANT_CATEGORIES = [
    "grocery",
    "restaurant",
    "fuel",
    "retail",
    "electronics",
    "travel",
    "entertainment",
    "healthcare",
    "online_services",
    "cash_advance",
]
# Prior likelihood each category appears in a *fraudulent* transaction.
CATEGORY_FRAUD_WEIGHT = {
    "grocery": 0.4,
    "restaurant": 0.5,
    "fuel": 0.7,
    "retail": 0.9,
    "electronics": 1.8,
    "travel": 1.6,
    "entertainment": 1.0,
    "healthcare": 0.5,
    "online_services": 1.7,
    "cash_advance": 2.4,
}
DEVICE_TYPES = ["mobile", "web", "pos", "atm"]
COUNTRIES = ["ZA", "US", "GB", "NG", "IN", "BR", "RU", "CN", "DE", "AE"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(rows: int, fraud_rate: float, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # --- base (legitimate-leaning) distributions -------------------------
    # Amounts follow a heavy-tailed log-normal, like real spend.
    amount = np.round(rng.lognormal(mean=3.2, sigma=1.1, size=rows), 2)
    amount = np.clip(amount, 0.5, 25000.0)

    # Customer historical average spend, per synthetic customer.
    n_customers = max(1, rows // 20)
    customer_id = rng.integers(0, n_customers, size=rows)
    customer_avg = rng.lognormal(mean=3.2, sigma=0.6, size=n_customers)
    amount_to_avg_ratio = np.round(amount / customer_avg[customer_id], 3)

    # Timestamps across a 90-day window.
    start = datetime(2025, 1, 1)
    offsets = rng.integers(0, 90 * 24 * 3600, size=rows)
    timestamp = np.array([start + timedelta(seconds=int(s)) for s in offsets])
    hour = np.array([t.hour for t in timestamp])
    day_of_week = np.array([t.weekday() for t in timestamp])

    merchant_category = rng.choice(MERCHANT_CATEGORIES, size=rows)
    device_type = rng.choice(DEVICE_TYPES, size=rows, p=[0.45, 0.30, 0.20, 0.05])
    card_present = np.isin(device_type, ["pos", "atm"]).astype(int)

    # Home country mostly ZA; small share of legitimately foreign activity.
    is_foreign = rng.random(rows) < 0.08
    country = np.where(
        is_foreign,
        rng.choice([c for c in COUNTRIES if c != "ZA"], size=rows),
        "ZA",
    )
    distance_from_home_km = np.where(
        is_foreign,
        np.round(rng.uniform(500, 12000, size=rows), 1),
        np.round(np.abs(rng.normal(8, 15, size=rows)), 1),
    )

    # Velocity features (transactions per window, seconds since last txn).
    txn_count_1h = rng.poisson(0.6, size=rows)
    txn_count_24h = rng.poisson(6.0, size=rows)
    seconds_since_last_txn = np.round(rng.exponential(9000, size=rows), 0)

    cat_weight = np.array([CATEGORY_FRAUD_WEIGHT[c] for c in merchant_category])

    # --- fraud latent score ----------------------------------------------
    # Linear combination of risk drivers pushed through a sigmoid; the
    # intercept is calibrated so the realised fraud share matches fraud_rate.
    z = (
        0.85 * np.log1p(amount_to_avg_ratio)
        + 0.60 * (hour < 6).astype(float)
        + 0.90 * is_foreign.astype(float)
        + 0.55 * (1 - card_present)
        + 0.0009 * distance_from_home_km
        + 0.35 * np.log1p(txn_count_1h)
        + 0.45 * np.log1p(cat_weight)
        - 0.15 * np.log1p(seconds_since_last_txn / 3600.0)
        + rng.normal(0, 0.7, size=rows)  # irreducible noise
    )

    # Calibrate intercept via bisection so mean(prob) ≈ fraud_rate.
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(z + mid).mean() > fraud_rate:
            hi = mid
        else:
            lo = mid
    intercept = (lo + hi) / 2
    prob = _sigmoid(z + intercept)
    is_fraud = (rng.random(rows) < prob).astype(int)

    # Fraudulent transactions tend to be larger and more velocity-heavy —
    # amplify a subset to sharpen the (still noisy) signal.
    boost = (is_fraud == 1) & (rng.random(rows) < 0.5)
    amount[boost] = np.round(amount[boost] * rng.uniform(2, 6, size=boost.sum()), 2)
    amount_to_avg_ratio[boost] = np.round(
        amount[boost] / customer_avg[customer_id][boost], 3
    )
    txn_count_1h[boost] += rng.integers(1, 6, size=boost.sum())

    df = pd.DataFrame(
        {
            "transaction_id": [str(uuid.uuid4()) for _ in range(rows)],
            "timestamp": timestamp,
            "customer_id": customer_id.astype(str),
            "amount": amount,
            "merchant_category": merchant_category,
            "device_type": device_type,
            "card_present": card_present,
            "country": country,
            "is_foreign": is_foreign.astype(int),
            "distance_from_home_km": distance_from_home_km,
            "amount_to_avg_ratio": amount_to_avg_ratio,
            "hour": hour,
            "day_of_week": day_of_week,
            "txn_count_1h": txn_count_1h,
            "txn_count_24h": txn_count_24h,
            "seconds_since_last_txn": seconds_since_last_txn,
            "is_fraud": is_fraud,
        }
    )
    return df.sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic fraud data.")
    p.add_argument("--rows", type=int, default=200_000)
    p.add_argument("--fraud-rate", type=float, default=0.017)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="data/transactions.csv")
    args = p.parse_args()

    df = generate(args.rows, args.fraud_rate, args.seed)
    df.to_csv(args.out, index=False)
    realised = df["is_fraud"].mean()
    print(
        f"Wrote {len(df):,} rows to {args.out} "
        f"(fraud share {realised:.4f}, target {args.fraud_rate:.4f})"
    )


if __name__ == "__main__":
    main()
