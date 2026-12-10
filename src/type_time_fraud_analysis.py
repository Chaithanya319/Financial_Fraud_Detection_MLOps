import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

results = []

for file in files:

    df = pd.read_parquet(
        file,
        columns=["step", "type", "isFraud"]
    )

    summary = (
        df.groupby(["type", "isFraud"])
        .agg(
            Total_Transactions=("isFraud", "count"),
            First_Step=("step", "min"),
            Last_Step=("step", "max")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby(["type", "isFraud"])
    .agg(
        Total_Transactions=("Total_Transactions", "sum"),
        First_Step=("First_Step", "min"),
        Last_Step=("Last_Step", "max")
    )
    .reset_index()
)

final_summary["Class"] = final_summary["isFraud"].map({
    0: "Genuine",
    1: "Fraud"
})

print("\nFRAUD DISTRIBUTION BY TRANSACTION TYPE AND TIME")
print("=" * 75)

print(
    final_summary[
        [
            "type",
            "Class",
            "Total_Transactions",
            "First_Step",
            "Last_Step"
        ]
    ].to_string(index=False)
)

print("\nTYPE AND TIME FRAUD ANALYSIS COMPLETED")