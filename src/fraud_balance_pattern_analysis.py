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
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud"
        ]
    )

    df["Origin_Balance_Change"] = (
        df["oldbalanceOrg"] - df["newbalanceOrig"]
    )

    df["Destination_Balance_Change"] = (
        df["newbalanceDest"] - df["oldbalanceDest"]
    )

    summary = (
        df.groupby(["isFraud"])
        .agg(
            Total_Transactions=("isFraud", "count"),
            Avg_Origin_Before=("oldbalanceOrg", "mean"),
            Avg_Origin_After=("newbalanceOrig", "mean"),
            Avg_Destination_Before=("oldbalanceDest", "mean"),
            Avg_Destination_After=("newbalanceDest", "mean"),
            Avg_Origin_Change=("Origin_Balance_Change", "mean"),
            Avg_Destination_Change=("Destination_Balance_Change", "mean")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby("isFraud")
    .agg({
        "Total_Transactions": "sum",
        "Avg_Origin_Before": lambda x: (
            x * final_df.loc[x.index, "Total_Transactions"]
        ).sum() / final_df.loc[x.index, "Total_Transactions"].sum(),
        "Avg_Origin_After": lambda x: (
            x * final_df.loc[x.index, "Total_Transactions"]
        ).sum() / final_df.loc[x.index, "Total_Transactions"].sum(),
        "Avg_Destination_Before": lambda x: (
            x * final_df.loc[x.index, "Total_Transactions"]
        ).sum() / final_df.loc[x.index, "Total_Transactions"].sum(),
        "Avg_Destination_After": lambda x: (
            x * final_df.loc[x.index, "Total_Transactions"]
        ).sum() / final_df.loc[x.index, "Total_Transactions"].sum(),
        "Avg_Origin_Change": lambda x: (
            x * final_df.loc[x.index, "Total_Transactions"]
        ).sum() / final_df.loc[x.index, "Total_Transactions"].sum(),
        "Avg_Destination_Change": lambda x: (
            x * final_df.loc[x.index, "Total_Transactions"]
        ).sum() / final_df.loc[x.index, "Total_Transactions"].sum()
    })
    .reset_index()
)

final_summary["Class"] = final_summary["isFraud"].map({
    0: "Genuine",
    1: "Fraud"
})

print("\nFRAUD BALANCE PATTERN ANALYSIS")
print("=" * 90)

print(
    final_summary.drop(columns=["isFraud"]).to_string(index=False)
)

print("\nFRAUD BALANCE PATTERN ANALYSIS COMPLETED")