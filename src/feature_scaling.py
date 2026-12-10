import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Input directories
TRAIN_DIR = Path("data/processed/split_data/train")
TEST_DIR = Path("data/processed/split_data/test")

# Output directories
OUTPUT_DIR = Path("data/processed/scaled_data")
SCALED_TRAIN_DIR = OUTPUT_DIR / "train"
SCALED_TEST_DIR = OUTPUT_DIR / "test"

SCALED_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
SCALED_TEST_DIR.mkdir(parents=True, exist_ok=True)

SCALER_DIR = Path("models")
SCALER_DIR.mkdir(parents=True, exist_ok=True)

SCALER_PATH = SCALER_DIR / "standard_scaler.pkl"

# Numerical features to scale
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

print("STARTING FEATURE SCALING")
print("=" * 65)

# --------------------------------------------------
# PART 1: FIT SCALER USING TRAINING DATA ONLY
# --------------------------------------------------

scaler = StandardScaler()

train_files = sorted(TRAIN_DIR.glob("*.parquet"))
test_files = sorted(TEST_DIR.glob("*.parquet"))

print("\nFITTING SCALER ON TRAINING DATA")

for file in train_files:

    df = pd.read_parquet(file, columns=NUMERIC_FEATURES)

    scaler.partial_fit(df[NUMERIC_FEATURES])

    print("Fitted:", file.name)

# Save fitted scaler
joblib.dump(scaler, SCALER_PATH)

print("\nSCALER FITTING COMPLETED")

# --------------------------------------------------
# PART 2: TRANSFORM TRAINING DATA
# --------------------------------------------------

train_records = 0

print("\nSCALING TRAINING DATA")

for file in train_files:

    df = pd.read_parquet(file)

    df[NUMERIC_FEATURES] = scaler.transform(
        df[NUMERIC_FEATURES]
    )

    df.to_parquet(
        SCALED_TRAIN_DIR / file.name,
        index=False
    )

    train_records += len(df)

    print("Scaled:", file.name)

# --------------------------------------------------
# PART 3: TRANSFORM TESTING DATA
# --------------------------------------------------

test_records = 0

print("\nSCALING TESTING DATA")

for file in test_files:

    df = pd.read_parquet(file)

    df[NUMERIC_FEATURES] = scaler.transform(
        df[NUMERIC_FEATURES]
    )

    df.to_parquet(
        SCALED_TEST_DIR / file.name,
        index=False
    )

    test_records += len(df)

    print("Scaled:", file.name)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("FEATURE SCALING COMPLETED")
print("=" * 65)

print("Training records:", train_records)
print("Testing records:", test_records)
print("Numerical features scaled:", len(NUMERIC_FEATURES))
print("Categorical feature kept unchanged: type")
print("Target column kept unchanged: isFraud")
print("Scaler saved at:", SCALER_PATH)
print("Output directory:", OUTPUT_DIR)

print("\nFEATURE SCALING STATUS:")

if train_records == 5090096 and test_records == 1272524:
    print("PASSED")
else:
    print("CHECK REQUIRED")

print("\nFEATURE SCALING PROCESS COMPLETED")