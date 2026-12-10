import csv
from pathlib import Path
from datetime import datetime


ROOT_DIR = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "prediction_logs.csv"


def log_prediction(transaction, result):

    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "timestamp",
                "step",
                "type",
                "amount",
                "oldbalanceOrg",
                "newbalanceOrig",
                "oldbalanceDest",
                "newbalanceDest",
                "prediction",
                "result",
                "fraud_probability"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            transaction["step"],
            transaction["type"],
            transaction["amount"],
            transaction["oldbalanceOrg"],
            transaction["newbalanceOrig"],
            transaction["oldbalanceDest"],
            transaction["newbalanceDest"],
            result["prediction"],
            result["result"],
            result["fraud_probability"]
        ])

    print("Prediction logged successfully.")