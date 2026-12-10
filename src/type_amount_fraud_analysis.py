import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

results = []

for file in files:

    df = pd.read_parquet(
        file,
        columns=["type", "amount", "isFraud"]
    )

    summary = (
        df.groupby(["type", "isFraud"])
        .agg(
            Total_Transactions=("amount", "count"),
            Total_Amount=("amount", "sum"),
            Average_Amount=("amount", "mean")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby(["type", "isFraud"])
    .agg(
        Total_Transactions=("Total_Transactions", "sum"),
        Total_Amount=("Total_Amount", "sum")
    )
    .reset_index()
)

final_summary["Average_Amount"] = (
    final_summary["Total_Amount"]
    / final_summary["Total_Transactions"]
)

final_summary["Class"] = final_summary["isFraud"].map({
    0: "Genuine",
    1: "Fraud"
})

print("\nTRANSACTION TYPE AND AMOUNT FRAUD ANALYSIS")
print("=" * 75)

print(
    final_summary[
        [
            "type",
            "Class",
            "Total_Transactions",
            "Total_Amount",
            "Average_Amount"
        ]
    ].to_string(index=False)
)

print("\nTYPE AND AMOUNT FRAUD ANALYSIS COMPLETED")