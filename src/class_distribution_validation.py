import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/preprocessed_data")

files = sorted(DATA_DIR.glob("*.parquet"))

class_counts = {0: 0, 1: 0}
total_records = 0

print("STARTING CLASS DISTRIBUTION VALIDATION")
print("=" * 60)

for file in files:

    df = pd.read_parquet(file, columns=["isFraud"])

    counts = df["isFraud"].value_counts()

    for label in class_counts:
        class_counts[label] += int(counts.get(label, 0))

    total_records += len(df)

genuine = class_counts[0]
fraud = class_counts[1]

print("\nCLASS DISTRIBUTION")
print("=" * 60)

print(f"Genuine Transactions: {genuine:,}")
print(f"Fraudulent Transactions: {fraud:,}")

print(f"\nGenuine Percentage: {genuine / total_records * 100:.6f}%")
print(f"Fraud Percentage: {fraud / total_records * 100:.6f}%")

print(f"\nTotal Records: {total_records:,}")

print("\nVALIDATION STATUS")

if (
    total_records == 6362620
    and genuine == 6354407
    and fraud == 8213
):
    print("PASSED")
else:
    print("CHECK REQUIRED")

print("\nCLASS DISTRIBUTION VALIDATION COMPLETED")