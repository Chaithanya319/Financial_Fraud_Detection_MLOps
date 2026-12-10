import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

class_counts = {0: 0, 1: 0}

for file in files:

    df = pd.read_parquet(
        file,
        columns=["isFraud"]
    )

    counts = df["isFraud"].value_counts()

    for label, count in counts.items():
        class_counts[int(label)] += int(count)

total_records = sum(class_counts.values())

results = pd.DataFrame({
    "Transaction Class": [
        "Genuine",
        "Fraud"
    ],
    "Count": [
        class_counts[0],
        class_counts[1]
    ]
})

results["Percentage"] = (
    results["Count"] / total_records
) * 100

print("\nCLASS DISTRIBUTION ANALYSIS")
print("=" * 60)

print(results.to_string(index=False))

print("\nTotal Records:", total_records)

print("\nCLASS DISTRIBUTION ANALYSIS COMPLETED")