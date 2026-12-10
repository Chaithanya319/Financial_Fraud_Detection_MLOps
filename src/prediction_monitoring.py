import pandas as pd
from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
LOG_FILE = ROOT_DIR / "logs" / "prediction_logs.csv"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

def monitor_predictions():

    print("=" * 65)
    print("FINANCIAL FRAUD DETECTION - PREDICTION MONITORING")
    print("=" * 65)

    # Check log file
    if not LOG_FILE.exists():
        print("Prediction log file not found!")
        return

    # Load prediction logs
    df = pd.read_csv(LOG_FILE)

    if df.empty:
        print("No prediction records available.")
        return

    # Convert timestamp
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Calculate statistics
    total = len(df)

    fraud_count = (df["prediction"] == 1).sum()
    genuine_count = (df["prediction"] == 0).sum()

    fraud_percentage = (fraud_count / total) * 100
    genuine_percentage = (genuine_count / total) * 100

    avg_probability = df["fraud_probability"].mean()

    # Display monitoring results
    print("\nTRANSACTION SUMMARY")
    print("-" * 65)

    print(f"Total Predictions       : {total}")
    print(f"Fraud Predictions       : {fraud_count}")
    print(f"Genuine Predictions     : {genuine_count}")

    print(f"Fraud Prediction Rate   : {fraud_percentage:.2f}%")
    print(f"Genuine Prediction Rate : {genuine_percentage:.2f}%")

    print(f"Average Fraud Probability: {avg_probability:.6f}")

    # Prediction activity
    print("\nPREDICTION ACTIVITY")
    print("-" * 65)

    activity = (
        df.groupby(df["timestamp"].dt.date)
        .size()
        .reset_index(name="prediction_count")
    )

    print(activity.to_string(index=False))

    # Save monitoring report
    report_file = REPORT_DIR / "prediction_monitoring_report.csv"

    df.to_csv(report_file, index=False)

    print("\nMonitoring report saved:", report_file)

    print("\nMONITORING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    monitor_predictions()