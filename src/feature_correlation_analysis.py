import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/processed/financial_fraud_data")

columns = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud"
]

files = sorted(DATA_DIR.glob("*.parquet"))

total_rows = 0
sum_values = pd.Series(0.0, index=columns)
sum_squares = pd.Series(0.0, index=columns)
sum_products = pd.DataFrame(
    0.0,
    index=columns,
    columns=columns
)

for file in files:

    df = pd.read_parquet(file, columns=columns)

    df = df.astype("float64")

    total_rows += len(df)

    sum_values += df.sum()

    sum_squares += (df ** 2).sum()

    sum_products += df.T.dot(df)

means = sum_values / total_rows

covariance = (
    sum_products
    - total_rows * pd.DataFrame(
        {
            col: means * means[col]
            for col in columns
        },
        index=columns
    )
) / total_rows

variances = (
    sum_squares / total_rows
    - means ** 2
)

std = variances.clip(lower=0) ** 0.5

correlation = covariance.div(std, axis=0).div(std, axis=1)

fraud_correlation = (
    correlation["isFraud"]
    .drop("isFraud")
    .sort_values(ascending=False)
)

print("\nFEATURE CORRELATION WITH FRAUD")
print("=" * 65)

print(fraud_correlation.to_string())

print("\nTOTAL RECORDS ANALYZED:", total_rows)

print("\nFEATURE CORRELATION ANALYSIS COMPLETED")