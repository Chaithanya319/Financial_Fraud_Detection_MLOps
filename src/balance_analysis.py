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
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud"
        ]
    )

    df["Origin_Balance_Difference"] = (
        df["oldbalanceOrg"]
        - df["newbalanceOrig"]
    )

    df["Destination_Balance_Difference"] = (
        df["newbalanceDest"]
        - df["oldbalanceDest"]
    )

    df["Origin_Balance_Mismatch"] = (
        df["Origin_Balance_Difference"]
        != df["amount"]
    )

    summary = (
        df.groupby("isFraud")
        .agg(
            Transaction_Count=("amount", "count"),
            Average_Amount=("amount", "mean"),
            Average_Origin_Balance=("oldbalanceOrg", "mean"),
            Average_New_Origin_Balance=("newbalanceOrig", "mean"),
            Average_Destination_Balance=("oldbalanceDest", "mean"),
            Average_New_Destination_Balance=("newbalanceDest", "mean"),
            Origin_Balance_Mismatches=("Origin_Balance_Mismatch", "sum")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby("isFraud")
    .sum(numeric_only=True)
    .reset_index()
)

for column in [
    "Average_Amount",
    "Average_Origin_Balance",
    "Average_New_Origin_Balance",
    "Average_Destination_Balance",
    "Average_New_Destination_Balance"
]:
    final_summary[column] = (
        final_df[column] * final_df["Transaction_Count"]
    ).groupby(final_df["isFraud"]).sum().values / (
        final_summary["Transaction_Count"]
    )

final_summary["Transaction_Class"] = (
    final_summary["isFraud"].map({
        0: "Genuine",
        1: "Fraud"
    })
)

print("\nBALANCE ANALYSIS")
print("=" * 75)

print(
    final_summary[
        [
            "Transaction_Class",
            "Transaction_Count",
            "Average_Amount",
            "Average_Origin_Balance",
            "Average_New_Origin_Balance",
            "Average_Destination_Balance",
            "Average_New_Destination_Balance",
            "Origin_Balance_Mismatches"
        ]
    ].to_string(index=False)
)

print("\nBALANCE ANALYSIS COMPLETED")
