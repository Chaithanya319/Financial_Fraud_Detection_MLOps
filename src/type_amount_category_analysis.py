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

    df["Amount_Category"] = pd.cut(
        df["amount"],
        bins=[-1, 10000, 100000, 1000000, float("inf")],
        labels=["Low", "Medium", "High", "Very High"]
    )

    summary = (
        df.groupby(
            ["type", "Amount_Category"],
            observed=False
        )
        .agg(
            Total_Transactions=("isFraud", "count"),
            Fraud_Transactions=("isFraud", "sum")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby(
        ["type", "Amount_Category"],
        observed=False
    )[
        ["Total_Transactions", "Fraud_Transactions"]
    ]
    .sum()
    .reset_index()
)

final_summary["Genuine_Transactions"] = (
    final_summary["Total_Transactions"]
    - final_summary["Fraud_Transactions"]
)

final_summary["Fraud_Percentage"] = (
    final_summary["Fraud_Transactions"]
    / final_summary["Total_Transactions"].replace(0, pd.NA)
) * 100

print("\nFRAUD ANALYSIS BY TRANSACTION TYPE AND AMOUNT CATEGORY")
print("=" * 85)

print(final_summary.to_string(index=False))

print("\nTYPE AND AMOUNT CATEGORY ANALYSIS COMPLETED")