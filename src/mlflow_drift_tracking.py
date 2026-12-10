
from pathlib import Path

import mlflow
import pandas as pd


# Configuration
REPORT_PATH = Path("reports/data_drift_report.csv")

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Financial_Fraud_Detection")


# Load drift report
print("=" * 65)
print("MLFLOW - DATA DRIFT TRACKING")
print("=" * 65)

df = pd.read_csv(REPORT_PATH)

drift_count = (
    df["Drift_Status"] == "DRIFT DETECTED"
).sum()

total_features = len(df)

no_drift_count = total_features - drift_count


# Log drift information
with mlflow.start_run(run_name="Data_Drift_Monitoring"):

    mlflow.log_param("monitoring_type", "Training_vs_Test")
    mlflow.log_param("drift_detection_method", "KS_and_Chi_Square")

    mlflow.log_metric("total_features", total_features)
    mlflow.log_metric("drifted_features", int(drift_count))
    mlflow.log_metric("non_drifted_features", int(no_drift_count))

    mlflow.log_metric(
        "drift_percentage",
        float(drift_count / total_features * 100)
    )

    mlflow.log_artifact(
        str(REPORT_PATH),
        artifact_path="data_drift"
    )

    print("\nDrift report logged successfully.")

print("\nTotal features:", total_features)
print("Drifted features:", drift_count)
print("Non-drifted features:", no_drift_count)

print("\nMLFLOW DATA DRIFT TRACKING COMPLETED")
print("=" * 65)
