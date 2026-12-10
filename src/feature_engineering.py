import pandas as pd
import numpy as np
from pathlib import Path

# Input and output directories
INPUT_DIR = Path("data/processed/financial_fraud_data")
OUTPUT_DIR = Path("data/processed/feature_engineered_data")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Get all Parquet files
files = sorted(INPUT_DIR.glob("*.parquet"))

total_records = 0

print("STARTING FEATURE ENGINEERING")
print("=" * 60)

for file in files:

    print(f"Processing: {file.name}")

    df = pd.read_parquet(file)

    # 1. Origin balance change
    df["origBalanceChange"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    # 2. Destination balance change
    df["destBalanceChange"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    # 3. Origin balance error
    df["errorBalanceOrig"] = (
        df["oldbalanceOrg"]
        - df["amount"]
        - df["newbalanceOrig"]
    )

    # 4. Destination balance error
    df["errorBalanceDest"] = (
        df["oldbalanceDest"]
        + df["amount"]
        - df["newbalanceDest"]
    )

    # 5. Log transformation of transaction amount
    df["logAmount"] = np.log1p(df["amount"])

    # 6. Amount compared with origin balance
    df["amountToOrigBalance"] = np.divide(
        df["amount"],
        df["oldbalanceOrg"],
        out=np.zeros(len(df), dtype=float),
        where=df["oldbalanceOrg"].to_numpy() != 0
    )

    # 7. Amount compared with destination balance
    df["amountToDestBalance"] = np.divide(
        df["amount"],
        df["oldbalanceDest"],
        out=np.zeros(len(df), dtype=float),
        where=df["oldbalanceDest"].to_numpy() != 0
    )

    # Save engineered data separately
    output_file = OUTPUT_DIR / file.name

    df.to_parquet(output_file, index=False)

    total_records += len(df)

print("\n" + "=" * 60)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("Total records processed:", total_records)
print("Original features:", 11)
print("New features created:", 7)
print("Total features:", 18)
print("Output directory:", OUTPUT_DIR)