import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

results = []

for file in files:

    df = pd.read_parquet(
        file,
        columns=[
            "type",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "isFraud"
        ]
    )

    df["Origin_Balance_Mismatch"] = (
        (df["oldbalanceOrg"] - df["newbalanceOrig"])
        != df["amount"]
    )

    summary = (
        df.groupby(
            ["type", "isFraud"],
            observed=True
        )
        .agg(
            Total_Transactions=("isFraud", "count"),
            Mismatch_Count=("Origin_Balance_Mismatch", "sum")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby(
        ["type", "isFraud"],
        observed=True
    )[
        ["Total_Transactions", "Mismatch_Count"]
    ]
    .sum()
    .reset_index()
)

final_summary["Mismatch_Percentage"] = (
    final_summary["Mismatch_Count"]
    / final_summary["Total_Transactions"]
) * 100

final_summary["Transaction_Class"] = (
    final_summary["isFraud"].map({
        0: "Genuine",
        1: "Fraud"
    })
)

print("\nBALANCE MISMATCH ANALYSIS")
print("=" * 75)

print(
    final_summary[
        [
            "type",
            "Transaction_Class",
            "Total_Transactions",
            "Mismatch_Count",
            "Mismatch_Percentage"
        ]
    ].to_string(index=False)
)

print("\nBALANCE MISMATCH ANALYSIS COMPLETED")