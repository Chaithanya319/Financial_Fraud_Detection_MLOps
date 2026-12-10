import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

missing_counts = {}

total_rows = 0

for file in files:

    df = pd.read_parquet(file)

    total_rows += len(df)

    for column in df.columns:

        missing_counts[column] = (
            missing_counts.get(column, 0)
            + df[column].isnull().sum()
        )

summary = pd.DataFrame({
    "Missing Values": missing_counts
})

summary["Missing Percentage"] = (
    summary["Missing Values"] / total_rows * 100
)

print("\nMISSING VALUES ANALYSIS")
print("=" * 60)

print(summary.to_string())

print("\nTOTAL RECORDS:", total_rows)
print("TOTAL MISSING VALUES:", summary["Missing Values"].sum())

print("\nMISSING VALUES ANALYSIS COMPLETED")