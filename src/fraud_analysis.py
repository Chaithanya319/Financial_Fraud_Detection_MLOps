import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

results = []

for file in files:

    df = pd.read_parquet(
        file,
        columns=["type", "isFraud"]
    )

    summary = (
        df.groupby("type", observed=True)["isFraud"]
        .agg(["count", "sum"])
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby("type")
    .sum()
    .reset_index()
)

final_summary["Fraud Percentage"] = (
    final_summary["sum"] /
    final_summary["count"] * 100
)

final_summary.rename(
    columns={
        "count": "Total Transactions",
        "sum": "Fraud Transactions"
    },
    inplace=True
)

print("\nFRAUD ANALYSIS BY TRANSACTION TYPE")
print("=" * 60)
print(final_summary.to_string(index=False))

print("\nFRAUD ANALYSIS COMPLETED")