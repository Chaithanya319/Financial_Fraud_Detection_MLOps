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
        df.groupby(
            ["type", "isFraud"],
            observed=True
        )
        .size()
        .reset_index(name="Count")
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby(
        ["type", "isFraud"],
        observed=True
    )["Count"]
    .sum()
    .reset_index()
)

final_summary["Transaction Class"] = (
    final_summary["isFraud"]
    .map({
        0: "Genuine",
        1: "Fraud"
    })
)

print("\nTRANSACTION TYPE DISTRIBUTION")
print("=" * 65)

print(
    final_summary[
        ["type", "Transaction Class", "Count"]
    ].to_string(index=False)
)

print("\nTRANSACTION TYPE ANALYSIS COMPLETED")
