
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# LOAD SAVED ARTIFACTS
# --------------------------------------------------

MODEL_PATH = Path("models/best_model.pkl")
SCALER_PATH = Path("models/standard_scaler.pkl")

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
preprocessor = bundle["preprocessor"]
feature_columns = bundle["feature_columns"]

scaler = joblib.load(SCALER_PATH)


# --------------------------------------------------
# NUMERICAL FEATURES
# --------------------------------------------------

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "origBalanceChange",
    "destBalanceChange",
    "errorBalanceOrig",
    "errorBalanceDest",
    "logAmount",
    "amountToOrigBalance",
    "amountToDestBalance"
]


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def create_features(data):

    df = data.copy()

    df["origBalanceChange"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    df["destBalanceChange"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    df["errorBalanceOrig"] = (
        df["oldbalanceOrg"]
        - df["amount"]
        - df["newbalanceOrig"]
    )

    df["errorBalanceDest"] = (
        df["oldbalanceDest"]
        + df["amount"]
        - df["newbalanceDest"]
    )

    df["logAmount"] = np.log1p(df["amount"])

    df["amountToOrigBalance"] = np.divide(
        df["amount"],
        df["oldbalanceOrg"],
        out=np.zeros(len(df), dtype=float),
        where=df["oldbalanceOrg"].to_numpy() != 0
    )

    df["amountToDestBalance"] = np.divide(
        df["amount"],
        df["oldbalanceDest"],
        out=np.zeros(len(df), dtype=float),
        where=df["oldbalanceDest"].to_numpy() != 0
    )

    return df


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_transaction(transaction):

    df = pd.DataFrame([transaction])

    required_columns = [
        "step",
        "type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing input features: {missing}")

    if df[required_columns].isnull().any().any():
        raise ValueError("Input contains missing values.")

    if (df["amount"] < 0).any():
        raise ValueError("Transaction amount cannot be negative.")

    if (df["step"] < 0).any():
        raise ValueError("Transaction step cannot be negative.")

    if (df[["oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest"]] < 0).any().any():
        raise ValueError("Account balances cannot be negative.")

    valid_types = [
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]

    if df["type"].iloc[0] not in valid_types:
        raise ValueError("Invalid transaction type.")

    # Feature engineering
    df = create_features(df)

    # Select exact training features
    X = df[feature_columns].copy()

    # Apply the same saved scaler used during training
    X[NUMERIC_FEATURES] = scaler.transform(
        X[NUMERIC_FEATURES]
    )

    # Apply saved model preprocessing
    X_transformed = preprocessor.transform(X)

    # Prediction
    prediction = int(model.predict(X_transformed)[0])

    probability = float(
        model.predict_proba(X_transformed)[0][1]
    )

    return {
        "prediction": prediction,
        "result": "Fraud" if prediction == 1 else "Genuine",
        "fraud_probability": probability
    }


# --------------------------------------------------
# TEST EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    sample_transaction = {
        "step": 100,
        "type": "TRANSFER",
        "amount": 50000.0,
        "oldbalanceOrg": 60000.0,
        "newbalanceOrig": 10000.0,
        "oldbalanceDest": 20000.0,
        "newbalanceDest": 70000.0
    }

    print("=" * 65)
    print("FINANCIAL FRAUD DETECTION - DEPLOYMENT PIPELINE")
    print("=" * 65)

    result = predict_transaction(sample_transaction)

    print("\nTRANSACTION DETAILS")
    print(sample_transaction)

    print("\nPREDICTION RESULT")
    print("Prediction:", result["result"])
    print(
        "Fraud Probability:",
        round(result["fraud_probability"] * 100, 4),
        "%"
    )

    print("\nDEPLOYMENT PIPELINE TEST COMPLETED")
    print("=" * 65)
