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

    fraud_df = df[df["isFraud"] == 1]

    summary = (
        fraud_df.groupby("type")
        .agg(
            Fraud_Count=("amount", "count"),
            Total_Fraud_Amount=("amount", "sum"),
            Average_Fraud_Amount=("amount", "mean"),
            Minimum_Fraud_Amount=("amount", "min"),
            Maximum_Fraud_Amount=("amount", "max")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby("type")
    .agg(
        Fraud_Count=("Fraud_Count", "sum"),
        Total_Fraud_Amount=("Total_Fraud_Amount", "sum"),
        Average_Fraud_Amount=("Total_Fraud_Amount", "sum"),
        Minimum_Fraud_Amount=("Minimum_Fraud_Amount", "min"),
        Maximum_Fraud_Amount=("Maximum_Fraud_Amount", "max")
    )
    .reset_index()
)

final_summary["Average_Fraud_Amount"] = (
    final_summary["Average_Fraud_Amount"]
    / final_summary["Fraud_Count"]
)

print("\nFRAUD AMOUNT STATISTICS BY TRANSACTION TYPE")
print("=" * 75)

print(final_summary.to_string(index=False))

print("\nFRAUD AMOUNT STATISTICS COMPLETED")
