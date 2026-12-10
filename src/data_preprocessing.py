import pandas as pd
from pathlib import Path

INPUT_DIR = Path("data/processed/feature_engineered_data")
OUTPUT_DIR = Path("data/processed/preprocessed_data")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(INPUT_DIR.glob("*.parquet"))

# Fixed transaction type mapping across all files
type_mapping = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4
}

total_records = 0

print("STARTING CORRECTED DATA PREPROCESSING")
print("=" * 60)

for file in files:

    df = pd.read_parquet(file)

    # Remove unnecessary columns
    df = df.drop(
        columns=["nameOrig", "nameDest", "isFlaggedFraud"],
        errors="ignore"
    )

    # Apply consistent encoding
    df["type"] = df["type"].map(type_mapping)

    if df["type"].isna().any():
        raise ValueError("Unknown transaction type found!")

    # Save processed data
    output_file = OUTPUT_DIR / file.name

    df.to_parquet(output_file, index=False)

    total_records += len(df)

print("\n" + "=" * 60)
print("CORRECTED DATA PREPROCESSING COMPLETED")
print("=" * 60)

print("Total records processed:", total_records)
print("Transaction types encoded:", type_mapping)
print("Remaining columns:", len(df.columns))
print("Output directory:", OUTPUT_DIR)