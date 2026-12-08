# Credit Card Fraud Detection

A small, reproducible machine-learning project that classifies synthetic credit-card transactions as legitimate or potentially fraudulent. It generates a 3,000-row dataset with a 5% fraud rate, trains a class-weighted Random Forest, reports holdout metrics, saves the fitted model, and provides a command-line prediction tool.

> **Data note:** All generated transactions are synthetic. They do not represent real cardholders, banks, or transaction records. Metrics are an educational demonstration and should not be treated as evidence of real-world fraud detection performance.

## Project contents

- `fraud_data.py` creates the synthetic transaction dataset.
- `fraud_model.py` defines the preprocessing and Random Forest pipeline.
- `train.py` trains the model, evaluates it on a stratified holdout split, and saves the model and metrics.
- `predict.py` loads the saved model and classifies a transaction entered at the command line.
- `requirements.txt` lists the Python packages used by the project.

Training creates `data/synthetic_transactions.csv`, `artifacts/fraud_model.joblib`, and `artifacts/metrics.json`.

## Features in the generated data

The model uses transaction amount, hour, distance from the cardholder's usual location, merchant risk score, recent transaction count, international status, and card-present status. The synthetic generator gives fraudulent examples different distributions for these features, with overlap to avoid a perfectly separable dataset.

## Run on Windows

Open PowerShell in this project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python train.py
```

The training script prints accuracy, ROC-AUC, fraud precision, fraud recall, fraud F1, and the confusion matrix. It also saves those results in `artifacts/metrics.json`.

After training, classify a sample transaction:

```powershell
.\.venv\Scripts\python predict.py --amount 240 --hour 2 --distance-km 125 --merchant-risk 0.86 --transactions-24h 7 --international 1 --card-present 0
```

`international` and `card-present` accept `0` or `1`. `merchant-risk` must be between `0` and `1`; `hour` must be between `0` and `23`.

## Method

1. Generate 3,000 synthetic records, with exactly 5% labeled as fraud.
2. Split the data into training and holdout sets using stratification and a fixed random seed.
3. Scale numeric features and fit a Random Forest with class weighting to account for the minority fraud class.
4. Report holdout metrics for the fraud class as well as overall accuracy and ROC-AUC.
5. Save the fitted preprocessing/model pipeline so predictions use the same steps as training.

The Random Forest does not require feature scaling, but scaling is included in the pipeline as a consistent preprocessing step and to make the workflow easy to extend to other estimators.

## Limitations

The patterns are designed into the synthetic generator, so model performance depends on those assumptions. Real fraud systems face changing behavior, costly false alarms, privacy constraints, and much more complex data. A useful next step would be to compare this baseline with a real, properly licensed dataset and to choose a decision threshold based on the cost of missed fraud and false alerts.
