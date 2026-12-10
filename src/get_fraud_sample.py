
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/processed/financial_fraud_data")

required_columns = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud"
]

print("=" * 65)
print("EXTRACTING A REAL FRAUD TRANSACTION")
print("=" * 65)

found = False

for file in sorted(DATA_DIR.glob("*.parquet")):

    df = pd.read_parquet(file, columns=required_columns)

    fraud_rows = df[df["isFraud"] == 1]

    if not fraud_rows.empty:

        sample = fraud_rows.iloc[0]

        print("\nFRAUD TRANSACTION FOUND")
        print("-" * 65)

        for column in required_columns[:-1]:
            print(f"{column}: {sample[column]}")

        print("\nActual fraud label:", int(sample["isFraud"]))

        print("\nEnter these seven values in your Streamlit application.")
        found = True
        break

if not found:
    print("No fraud transaction found.")

print("\nCOMPLETED")
print("=" * 65)