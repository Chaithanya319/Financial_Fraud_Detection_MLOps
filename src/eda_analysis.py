import pandas as pd
from pathlib import Path

# Processed dataset directory
DATA_DIR = Path("data/processed/financial_fraud_data")

# Get all Parquet files
files = sorted(DATA_DIR.glob("*.parquet"))

# Store results
transaction_counts = {}
transaction_amounts = {}

# Process files one by one
for file in files:

    df = pd.read_parquet(file, columns=["type", "amount"])

    for transaction_type, group in df.groupby("type", observed=True):

        transaction_counts[transaction_type] = (
            transaction_counts.get(transaction_type, 0) + len(group)
        )

        transaction_amounts[transaction_type] = (
            transaction_amounts.get(transaction_type, 0) + group["amount"].sum()
        )

# Create summary
summary = pd.DataFrame({
    "Transaction Count": transaction_counts,
    "Total Amount": transaction_amounts
})

summary = summary.sort_values(
    by="Transaction Count",
    ascending=False
)

print("\nTRANSACTION TYPE ANALYSIS")
print("=" * 50)
print(summary)

print("\nEDA ANALYSIS COMPLETED")