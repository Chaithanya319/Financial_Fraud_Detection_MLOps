import logging
from pathlib import Path

import pandas as pd

from config import RAW_DATA_PATH, TARGET_COLUMN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud"
]


def validate_dataset(file_path=RAW_DATA_PATH, chunksize=100000):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    logger.info("Starting dataset validation...")

    total_rows = 0
    fraud_count = 0
    genuine_count = 0
    missing_values = {}
    duplicate_count = 0
    actual_columns = None

    for chunk in pd.read_csv(file_path, chunksize=chunksize):

        total_rows += len(chunk)

        if actual_columns is None:
            actual_columns = list(chunk.columns)
            missing_values = {
                column: 0 for column in actual_columns
            }

        for column in chunk.columns:
            missing_values[column] += int(chunk[column].isna().sum())

        fraud_count += int((chunk[TARGET_COLUMN] == 1).sum())
        genuine_count += int((chunk[TARGET_COLUMN] == 0).sum())

        duplicate_count += int(chunk.duplicated().sum())

    missing_columns = [
        column for column in EXPECTED_COLUMNS
        if column not in actual_columns
    ]

    extra_columns = [
        column for column in actual_columns
        if column not in EXPECTED_COLUMNS
    ]

    print("\nDATASET VALIDATION REPORT")
    print("=" * 45)

    print("Dataset path:", file_path)
    print("Total rows:", total_rows)
    print("Total columns:", len(actual_columns))

    print("\nColumn names:")
    print(actual_columns)

    print("\nMissing columns:")
    print(missing_columns)

    print("\nUnexpected columns:")
    print(extra_columns)

    print("\nMissing values:")
    print(missing_values)

    print("\nDuplicate rows within individual chunks:", duplicate_count)

    print("\nGenuine transactions:", genuine_count)
    print("Fraudulent transactions:", fraud_count)

    fraud_percentage = (fraud_count / total_rows) * 100

    print("Fraud percentage:", round(fraud_percentage, 4), "%")

    print("\nValidation completed.")

    return {
        "total_rows": total_rows,
        "fraud_count": fraud_count,
        "genuine_count": genuine_count,
        "missing_columns": missing_columns,
        "missing_values": missing_values
    }


if __name__ == "__main__":
    validate_dataset()