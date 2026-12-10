import mlflow
import mlflow.pyfunc

import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
SCALER_PATH = PROJECT_ROOT / "models" / "standard_scaler.pkl"

EXPERIMENT_NAME = "Financial_Fraud_Detection"
REGISTERED_MODEL_NAME = "Financial_Fraud_Detection_XGBoost"


# --------------------------------------------------
# CUSTOM MLflow MODEL
# --------------------------------------------------

class FinancialFraudModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):

        bundle = joblib.load(context.artifacts["model_bundle"])

        self.model = bundle["model"]
        self.preprocessor = bundle["preprocessor"]
        self.feature_columns = bundle["feature_columns"]

        self.scaler = joblib.load(context.artifacts["scaler"])

    def predict(self, context, model_input, params=None):

        df = model_input.copy()

        # Feature engineering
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

        # Select training features
        X = df[self.feature_columns].copy()

        numeric_features = [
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

        # Apply saved scaler
        X[numeric_features] = self.scaler.transform(
            X[numeric_features]
        )

        # Apply saved preprocessor
        X_transformed = self.preprocessor.transform(X)

        # Prediction
        predictions = self.model.predict(X_transformed)

        probabilities = self.model.predict_proba(
            X_transformed
        )[:, 1]

        return pd.DataFrame({
            "prediction": predictions,
            "result": [
                "Fraud" if p == 1 else "Genuine"
                for p in predictions
            ],
            "fraud_probability": probabilities
        })


# --------------------------------------------------
# REGISTER MODEL
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("MLflow MODEL REGISTRATION")
    print("=" * 65)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment(EXPERIMENT_NAME)

    input_example = pd.DataFrame([{
        "step": 100,
        "type": "TRANSFER",
        "amount": 50000.0,
        "oldbalanceOrg": 60000.0,
        "newbalanceOrig": 10000.0,
        "oldbalanceDest": 20000.0,
        "newbalanceDest": 70000.0
    }])

    with mlflow.start_run(run_name="XGBoost_Model_Registration"):

        model_info = mlflow.pyfunc.log_model(
            name="financial_fraud_detection_model",
            python_model=FinancialFraudModel(),

            artifacts={
                "model_bundle": str(MODEL_PATH),
                "scaler": str(SCALER_PATH)
            },

            input_example=input_example,

            registered_model_name=REGISTERED_MODEL_NAME
        )

        print("\nMODEL REGISTRATION COMPLETED")

        print("Model URI:", model_info.model_uri)

        print("Registered Model:", REGISTERED_MODEL_NAME)

    print("\n" + "=" * 65)