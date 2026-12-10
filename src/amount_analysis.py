import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

files = sorted(DATA_DIR.glob("*.parquet"))

amounts = {
    0: [],
    1: []
}

for file in files:

    df = pd.read_parquet(
        file,
        columns=["amount", "isFraud"]
    )

    for label in [0, 1]:

        values = df.loc[
            df["isFraud"] == label,
            "amount"
        ].to_numpy()

        amounts[label].append(values)

results = []

for label in [0, 1]:

    all_amounts = np.concatenate(amounts[label])

    results.append({
        "Transaction Type": "Genuine" if label == 0 else "Fraud",
        "Count": len(all_amounts),
        "Mean": np.mean(all_amounts),
        "Median": np.median(all_amounts),
        "Minimum": np.min(all_amounts),
        "Maximum": np.max(all_amounts),
        "Total Amount": np.sum(all_amounts)
    })

final_summary = pd.DataFrame(results)

print("\nCORRECTED AMOUNT ANALYSIS")
print("=" * 75)
print(final_summary.to_string(index=False))

print("\nAMOUNT ANALYSIS COMPLETED")