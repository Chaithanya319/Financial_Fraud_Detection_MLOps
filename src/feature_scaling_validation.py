import pandas as pd
import numpy as np
import joblib

from pathlib import Path

TRAIN_DIR = Path("data/processed/scaled_data/train")
TEST_DIR = Path("data/processed/scaled_data/test")

SCALER_PATH = Path("models/standard_scaler.pkl")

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

print("=" * 65)
print("STARTING FEATURE SCALING VALIDATION")
print("=" * 65)

# Check scaler
if not SCALER_PATH.exists():
    raise FileNotFoundError("Scaler file not found!")

scaler = joblib.load(SCALER_PATH)
print("\nScaler file: FOUND")

# Check parquet files
train_files = sorted(TRAIN_DIR.glob("*.parquet"))
test_files = sorted(TEST_DIR.glob("*.parquet"))

print("Training files:", len(train_files))
print("Testing files:", len(test_files))

if len(train_files) != 64 or len(test_files) != 64:
    raise ValueError("Expected 64 training and 64 testing files!")

# Validate records and values
train_records = 0
test_records = 0

for file in train_files:
    df = pd.read_parquet(file)

    if not np.isfinite(df[NUMERIC_FEATURES].to_numpy()).all():
        raise ValueError(f"Invalid numerical values in {file.name}")

    if not df["isFraud"].isin([0, 1]).all():
        raise ValueError(f"Invalid target values in {file.name}")

    if not df["type"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError(f"Invalid transaction type in {file.name}")

    train_records += len(df)

for file in test_files:
    df = pd.read_parquet(file)

    if not np.isfinite(df[NUMERIC_FEATURES].to_numpy()).all():
        raise ValueError(f"Invalid numerical values in {file.name}")

    if not df["isFraud"].isin([0, 1]).all():
        raise ValueError(f"Invalid target values in {file.name}")

    if not df["type"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError(f"Invalid transaction type in {file.name}")

    test_records += len(df)

print("\nTRAINING RECORDS:", train_records)
print("TESTING RECORDS:", test_records)

print("\nNUMERICAL FEATURES:", len(NUMERIC_FEATURES))
print("INFINITE OR MISSING VALUES: NONE")
print("TARGET COLUMN: VALID")
print("TRANSACTION TYPE: VALID")

if train_records == 5090096 and test_records == 1272524:
    print("\nFEATURE SCALING VALIDATION: PASSED")
else:
    print("\nFEATURE SCALING VALIDATION: FAILED")

print("=" * 65)
print("VALIDATION COMPLETED")
print("=" * 65)