import os
import subprocess
import sys

# Set MLflow tracking URI
os.environ["MLFLOW_TRACKING_URI"] = (
    "sqlite:///D:/Financial_Fraud_Detection_MLOps/mlflow.db"
)

# Registered model details
MODEL_URI = "models:/Financial_Fraud_Detection_XGBoost/1"

# Start MLflow model serving
command = [
    sys.executable,
    "-m",
    "mlflow",
    "models",
    "serve",
    "--model-uri",
    MODEL_URI,
    "--host",
    "127.0.0.1",
    "--port",
    "5001",
    "--env-manager",
    "local"
]

print("=" * 60)
print("FINANCIAL FRAUD DETECTION - MODEL SERVING")
print("=" * 60)

print("Registered Model:", MODEL_URI)
print("Serving URL: http://127.0.0.1:5001")
print("Prediction Endpoint: /invocations")
print("Starting MLflow model server...")

subprocess.run(command, check=True)