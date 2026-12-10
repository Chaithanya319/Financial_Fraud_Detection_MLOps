import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.mlflow_api_client import predict_using_mlflow
from src.prediction_logger import log_prediction


st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="🔐",
    layout="wide"
)

st.title("🔐 Financial Fraud Detection System")
st.markdown("### AI-Powered Transaction Monitoring")
st.success("Connected to MLflow Model Serving API")

# Two-panel layout
left_col, right_col = st.columns([1, 1], gap="large")


# ==================================================
# LEFT PANEL - TRANSACTION PREDICTION
# ==================================================

with left_col:

    st.header("💳 Transaction Prediction")

    step = st.number_input(
        "Transaction Step", min_value=0, value=100
    )

    transaction_type = st.selectbox(
        "Transaction Type",
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    )

    amount = st.number_input(
        "Transaction Amount", min_value=0.0, value=50000.0
    )

    oldbalanceOrg = st.number_input(
        "Sender Previous Balance", min_value=0.0, value=60000.0
    )

    newbalanceOrig = st.number_input(
        "Sender New Balance", min_value=0.0, value=10000.0
    )

    oldbalanceDest = st.number_input(
        "Receiver Previous Balance", min_value=0.0, value=20000.0
    )

    newbalanceDest = st.number_input(
        "Receiver New Balance", min_value=0.0, value=70000.0
    )

    if st.button("🔍 Predict Fraud", use_container_width=True):

        transaction = {
            "step": step,
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest
        }

        try:
            result = predict_using_mlflow(transaction)
            log_prediction(transaction, result)

            st.subheader("Prediction Result")

            probability = result["fraud_probability"] * 100

            if result["prediction"] == 1:
                st.error("⚠️ Potential Fraudulent Transaction")
            else:
                st.success("✅ Transaction Classified as Genuine")

            st.metric("Prediction", result["result"])

            st.metric(
                "Fraud Probability",
                f"{probability:.4f}%"
            )

            st.progress(
                min(max(result["fraud_probability"], 0.0), 1.0)
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ==================================================
# RIGHT PANEL - MONITORING DASHBOARD
# ==================================================

with right_col:

    st.header("📊 Prediction Monitoring")

    LOG_FILE = ROOT_DIR / "logs" / "prediction_logs.csv"

    if LOG_FILE.exists():

        try:
            df = pd.read_csv(LOG_FILE)

            if not df.empty:

                df["timestamp"] = pd.to_datetime(
                    df["timestamp"], errors="coerce"
                )

                df["prediction"] = pd.to_numeric(
                    df["prediction"], errors="coerce"
                )

                df["fraud_probability"] = pd.to_numeric(
                    df["fraud_probability"], errors="coerce"
                )

                df = df.dropna(
                    subset=[
                        "timestamp",
                        "prediction",
                        "fraud_probability"
                    ]
                )

                total = len(df)
                fraud = int((df["prediction"] == 1).sum())
                genuine = int((df["prediction"] == 0).sum())

                fraud_rate = fraud / total * 100
                avg_probability = df["fraud_probability"].mean() * 100

                # Metrics
                c1, c2 = st.columns(2)

                c1.metric("Total Predictions", total)
                c2.metric("Fraud Predictions", fraud)

                c3, c4 = st.columns(2)

                c3.metric("Genuine Predictions", genuine)
                c4.metric("Fraud Rate", f"{fraud_rate:.2f}%")

                st.metric(
                    "Average Fraud Probability",
                    f"{avg_probability:.4f}%"
                )

                # Prediction chart
                st.subheader("Fraud vs Genuine")

                chart_data = pd.DataFrame({
                    "Category": ["Fraud", "Genuine"],
                    "Count": [fraud, genuine]
                }).set_index("Category")

                st.bar_chart(chart_data)

                # Activity chart
                st.subheader("Prediction Activity")

                activity = (
                    df.set_index("timestamp")
                    .resample("D")
                    .size()
                    .rename("Predictions")
                )

                st.line_chart(activity)

                # Recent records
                st.subheader("Recent Predictions")

                st.dataframe(
                    df.sort_values(
                        "timestamp", ascending=False
                    ).head(5),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No prediction records available.")

        except Exception as e:
            st.error(f"Monitoring error: {e}")

    else:
        st.info("Make a prediction to start monitoring.")


st.divider()

st.caption(
    "Financial Fraud Detection | Machine Learning & MLOps Project"
)