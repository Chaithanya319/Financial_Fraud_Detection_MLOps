import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

total_records = 0
total_duplicates = 0

for file in files:

    df = pd.read_parquet(file)

    total_records += len(df)

    duplicates = df.duplicated().sum()

    total_duplicates += duplicates

    print(
        f"{file.name}: "
        f"Records = {len(df)}, "
        f"Duplicates = {duplicates}"
    )

print("\nDUPLICATE RECORDS ANALYSIS")
print("=" * 55)

print("Total Records:", total_records)
print("Total Duplicates:", total_duplicates)

print(
    "Duplicate Percentage:",
    round(total_duplicates / total_records * 100, 4),
    "%"
)

print("\nDUPLICATE ANALYSIS COMPLETED")