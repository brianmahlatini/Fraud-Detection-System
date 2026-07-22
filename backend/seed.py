"""Seed the running API with synthetic scored transactions.

Generates realistic transactions with the shared data generator and POSTs them
through the live scoring endpoint, so the dashboard has data to display. Run
this after the API is up:

    python -m backend.seed --api http://localhost:8000 --count 1000
"""
from __future__ import annotations

import argparse
import time

import httpx

from data.generate_data import generate

# Columns the API accepts (drop the training-only label + ids we regenerate).
_API_FIELDS = [
    "customer_id",
    "amount",
    "merchant_category",
    "device_type",
    "country",
    "card_present",
    "is_foreign",
    "distance_from_home_km",
    "amount_to_avg_ratio",
    "hour",
    "day_of_week",
    "txn_count_1h",
    "txn_count_24h",
    "seconds_since_last_txn",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Seed the fraud API with transactions.")
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--batch", type=int, default=200)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    df = generate(rows=args.count, fraud_rate=0.03, seed=args.seed)
    records = df[_API_FIELDS].to_dict(orient="records")
    for r in records:
        r["customer_id"] = str(r["customer_id"])
        r["card_present"] = int(r["card_present"])
        r["is_foreign"] = int(r["is_foreign"])
        r["txn_count_1h"] = int(r["txn_count_1h"])
        r["txn_count_24h"] = int(r["txn_count_24h"])
        r["hour"] = int(r["hour"])
        r["day_of_week"] = int(r["day_of_week"])

    sent = 0
    with httpx.Client(base_url=args.api, timeout=60) as client:
        for i in range(0, len(records), args.batch):
            chunk = records[i : i + args.batch]
            resp = client.post("/api/v1/score/batch", json={"transactions": chunk})
            resp.raise_for_status()
            flagged = sum(d["is_fraud_prediction"] for d in resp.json())
            sent += len(chunk)
            print(f"  scored {sent}/{len(records)} ({flagged} flagged in this batch)")
            time.sleep(0.05)
    print(f"Done. Seeded {sent} transactions to {args.api}.")


if __name__ == "__main__":
    main()
