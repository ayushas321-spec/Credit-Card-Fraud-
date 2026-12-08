"""Generate data, train the classifier, and save holdout metrics."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from fraud_data import FEATURE_COLUMNS, TARGET_COLUMN, generate_transactions
from fraud_model import build_model

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_PATH = DATA_DIR / "synthetic_transactions.csv"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    data = generate_transactions()
    data.to_csv(DATA_PATH, index=False)

    features = data[FEATURE_COLUMNS]
    labels = data[TARGET_COLUMN]
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = build_model()
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_holdout)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "dataset": "synthetic credit-card transactions",
        "records": int(len(data)),
        "fraud_rate": float(labels.mean()),
        "split": {"train": int(len(x_train)), "holdout": int(len(x_holdout))},
        "threshold": 0.5,
        "accuracy": float(accuracy_score(y_holdout, predictions)),
        "roc_auc": float(roc_auc_score(y_holdout, probabilities)),
        "fraud_precision": float(precision_score(y_holdout, predictions, zero_division=0)),
        "fraud_recall": float(recall_score(y_holdout, predictions, zero_division=0)),
        "fraud_f1": float(f1_score(y_holdout, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_holdout, predictions).tolist(),
        "confusion_matrix_labels": ["legitimate", "fraud"],
    }

    joblib.dump(
        {"pipeline": model, "feature_columns": FEATURE_COLUMNS},
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Records: {metrics['records']} ({metrics['fraud_rate']:.1%} fraud)")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"Fraud precision: {metrics['fraud_precision']:.3f}")
    print(f"Fraud recall: {metrics['fraud_recall']:.3f}")
    print(f"Fraud F1: {metrics['fraud_f1']:.3f}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
