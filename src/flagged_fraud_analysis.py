import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

results = []

for file in files:

    df = pd.read_parquet(
        file,
        columns=["isFlaggedFraud", "isFraud"]
    )

    summary = (
        df.groupby(
            ["isFlaggedFraud", "isFraud"]
        )
        .size()
        .reset_index(name="Count")
    )

    results.append(summary)

final_df = pd.concat(results, ignore_index=True)

final_summary = (
    final_df.groupby(
        ["isFlaggedFraud", "isFraud"]
    )["Count"]
    .sum()
    .reset_index()
)

print("\nFLAGGED FRAUD ANALYSIS")
print("=" * 65)

print(final_summary.to_string(index=False))

print("\nFLAGGED FRAUD SUMMARY")
print("-" * 65)

total_flagged = final_summary.loc[
    final_summary["isFlaggedFraud"] == 1,
    "Count"
].sum()

actual_fraud = final_summary.loc[
    final_summary["isFraud"] == 1,
    "Count"
].sum()

fraud_flagged = final_summary.loc[
    (final_summary["isFlaggedFraud"] == 1)
    & (final_summary["isFraud"] == 1),
    "Count"
].sum()

print("Total Flagged Transactions:", total_flagged)
print("Total Fraud Transactions:", actual_fraud)
print("Fraud Transactions Flagged:", fraud_flagged)
print("Fraud Transactions Not Flagged:", actual_fraud - fraud_flagged)

print("\nFLAGGED FRAUD ANALYSIS COMPLETED")
