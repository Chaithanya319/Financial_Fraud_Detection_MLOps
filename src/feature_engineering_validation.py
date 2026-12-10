import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/processed/feature_engineered_data")

files = sorted(DATA_DIR.glob("*.parquet"))

expected_features = [
    "origBalanceChange",
    "destBalanceChange",
    "errorBalanceOrig",
    "errorBalanceDest",
    "logAmount",
    "amountToOrigBalance",
    "amountToDestBalance"
]

total_records = 0
missing_values = pd.Series(dtype="int64")
infinite_values = pd.Series(dtype="int64")
all_columns = None

print("STARTING FEATURE ENGINEERING VALIDATION")
print("=" * 65)

for file in files:

    df = pd.read_parquet(file)

    total_records += len(df)

    if all_columns is None:
        all_columns = df.columns.tolist()

        print("\nTOTAL COLUMNS:", len(all_columns))

        print("\nNEW FEATURES CHECK:")
        for feature in expected_features:
            print(feature, ":", "PRESENT" if feature in all_columns else "MISSING")

        missing_values = pd.Series(0, index=all_columns)
        infinite_values = pd.Series(0, index=all_columns)

    missing_values += df.isnull().sum()

    numeric_df = df.select_dtypes(include=[np.number])

    infinite_values += np.isinf(numeric_df).sum().reindex(
        all_columns, fill_value=0
    )

print("\n" + "=" * 65)
print("MISSING VALUES")
print("=" * 65)
print(missing_values.to_string())

print("\n" + "=" * 65)
print("INFINITE VALUES")
print("=" * 65)
print(infinite_values.to_string())

print("\nTOTAL RECORDS:", total_records)

print("\nVALIDATION STATUS:")

if (
    total_records == 6362620
    and all(feature in all_columns for feature in expected_features)
    and missing_values.sum() == 0
    and infinite_values.sum() == 0
):
    print("PASSED")
else:
    print("CHECK REQUIRED")

print("\nFEATURE ENGINEERING VALIDATION COMPLETED")