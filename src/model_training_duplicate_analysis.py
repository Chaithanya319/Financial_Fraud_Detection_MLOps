
import pandas as pd
from pathlib import Path

DATA_PATH = Path(
    "data/processed/model_training_data/balanced_training_data.parquet"
)

df = pd.read_parquet(DATA_PATH)

print("=" * 65)
print("DUPLICATE RECORD ANALYSIS")
print("=" * 65)

# Identify duplicate rows
duplicates = df[df.duplicated(keep=False)].copy()

print("\nTotal duplicate rows:", len(duplicates))

# Display duplicate records
print("\nDUPLICATE RECORDS:")
print(duplicates.to_string(index=False))

# Check duplicate groups by target
print("\nDUPLICATE CLASS DISTRIBUTION:")
print(
    duplicates.groupby(
        list(df.columns.drop("isFraud"))
    )["isFraud"].value_counts()
)

# Check whether identical features have conflicting labels
feature_columns = [
    col for col in df.columns if col != "isFraud"
]

label_counts = (
    df.groupby(feature_columns, dropna=False)["isFraud"]
    .nunique()
)

conflicting_groups = label_counts[label_counts > 1]

print("\nDUPLICATE FEATURE GROUPS WITH CONFLICTING LABELS:")
print(len(conflicting_groups))

print("\n" + "=" * 65)
print("DUPLICATE ANALYSIS COMPLETED")
print("=" * 65)