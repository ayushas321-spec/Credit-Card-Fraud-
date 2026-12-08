"""Classify a transaction using the model saved by train.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "fraud_model.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score a synthetic transaction example.")
    parser.add_argument("--amount", type=float, required=True, help="Transaction amount")
    parser.add_argument("--hour", type=int, required=True, help="Hour of day, from 0 to 23")
    parser.add_argument("--distance-km", type=float, required=True, help="Distance from usual location")
    parser.add_argument("--merchant-risk", type=float, required=True, help="Merchant risk score, from 0 to 1")
    parser.add_argument("--transactions-24h", type=int, required=True, help="Recent transaction count")
    parser.add_argument("--international", type=int, choices=(0, 1), required=True, help="1 if international")
    parser.add_argument("--card-present", type=int, choices=(0, 1), required=True, help="1 if card was present")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run 'python train.py' first.")
    if args.amount < 0 or args.distance_km < 0 or args.transactions_24h < 0:
        raise SystemExit("Amount, distance, and transaction count must be non-negative.")
    if not 0 <= args.hour <= 23:
        raise SystemExit("Hour must be between 0 and 23.")
    if not 0 <= args.merchant_risk <= 1:
        raise SystemExit("Merchant risk must be between 0 and 1.")

    saved = joblib.load(MODEL_PATH)
    transaction = pd.DataFrame(
        [
            {
                "amount": args.amount,
                "transaction_hour": args.hour,
                "distance_from_home_km": args.distance_km,
                "merchant_risk_score": args.merchant_risk,
                "transactions_last_24h": args.transactions_24h,
                "is_international": args.international,
                "card_present": args.card_present,
            }
        ],
        columns=saved["feature_columns"],
    )

    probability = float(saved["pipeline"].predict_proba(transaction)[0, 1])
    prediction = "potentially fraudulent" if probability >= 0.5 else "likely legitimate"
    print(f"Prediction: {prediction}")
    print(f"Estimated fraud probability: {probability:.1%}")
    print("This is a synthetic-data demonstration, not a financial decision system.")


if __name__ == "__main__":
    main()
