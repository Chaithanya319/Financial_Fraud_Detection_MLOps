
import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(
    "data/processed/model_training_data/balanced_training_data.parquet"
)

print("=" * 65)
print("MODEL TRAINING DATA VALIDATION")
print("=" * 65)

# Load dataset
df = pd.read_parquet(DATA_PATH)

# Basic information
print("\nDATASET INFORMATION")
print("-" * 65)
print("Shape:", df.shape)
print("Total records:", len(df))
print("Total columns:", len(df.columns))

# Class distribution
print("\nCLASS DISTRIBUTION")
print("-" * 65)
print(df["isFraud"].value_counts())

# Feature information
print("\nFEATURES")
print("-" * 65)
print("Input features:", len(df.columns) - 1)
print(list(df.columns))

# Missing values
print("\nMISSING VALUE CHECK")
print("-" * 65)
print("Total missing values:", df.isnull().sum().sum())

# Infinite values
numeric_df = df.select_dtypes(include=[np.number])

print("\nINFINITE VALUE CHECK")
print("-" * 65)
print(
    "Infinite values:",
    np.isinf(numeric_df.to_numpy()).sum()
)

# Duplicate check
print("\nDUPLICATE CHECK")
print("-" * 65)
print("Duplicate records:", df.duplicated().sum())

# Target validation
print("\nTARGET VALIDATION")
print("-" * 65)
print("Target values:", sorted(df["isFraud"].unique()))

# Type validation
print("\nTRANSACTION TYPE VALIDATION")
print("-" * 65)
print("Type values:", sorted(df["type"].unique()))

# Final validation
assert len(df) == 137970
assert (df["isFraud"] == 0).sum() == 131400
assert (df["isFraud"] == 1).sum() == 6570
assert df.isnull().sum().sum() == 0
assert np.isfinite(numeric_df.to_numpy()).all()
# Duplicate analysis
duplicate_count = df.duplicated().sum()

print("\nDuplicate records:", duplicate_count)
print("Duplicate treatment: Retained")

assert set(df["isFraud"].unique()) == {0, 1}
assert len(df.columns) - 1 == 14
assert set(df["type"].unique()).issubset({0, 1, 2, 3, 4})

print("\n" + "=" * 65)
print("FINAL VALIDATION")
print("=" * 65)
print("VALIDATION: PASSED")
print("MODEL TRAINING DATA IS READY")
print("=" * 65)
