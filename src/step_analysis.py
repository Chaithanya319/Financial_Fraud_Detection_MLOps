import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

results = []

for file in files:

    df = pd.read_parquet(
        file,
        columns=["step", "isFraud"]
    )

    summary = (
        df.groupby("step")
        .agg(
            Total_Transactions=("isFraud", "count"),
            Fraud_Transactions=("isFraud", "sum")
        )
        .reset_index()
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby("step")[
        ["Total_Transactions", "Fraud_Transactions"]
    ]
    .sum()
    .reset_index()
)

final_summary["Fraud_Percentage"] = (
    final_summary["Fraud_Transactions"]
    / final_summary["Total_Transactions"]
) * 100

print("\nTRANSACTION STEP ANALYSIS")
print("=" * 65)

print("Total Time Steps:", len(final_summary))
print("First Step:", final_summary["step"].min())
print("Last Step:", final_summary["step"].max())

print("\nTOP 10 STEPS WITH HIGHEST FRAUD COUNTS")

print(
    final_summary.nlargest(
        10, "Fraud_Transactions"
    ).to_string(index=False)
)

print("\nTOP 10 STEPS WITH HIGHEST FRAUD PERCENTAGE")

print(
    final_summary.nlargest(
        10, "Fraud_Percentage"
    ).to_string(index=False)
)

print("\nFIRST 10 TIME STEPS")

print(
    final_summary.head(10).to_string(index=False)
)

print("\nLAST 10 TIME STEPS")

print(
    final_summary.tail(10).to_string(index=False)
)

print("\nTRANSACTION STEP ANALYSIS COMPLETED")