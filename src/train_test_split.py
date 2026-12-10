import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Input and output directories
INPUT_DIR = Path("data/processed/preprocessed_data")
OUTPUT_DIR = Path("data/processed/split_data")

TRAIN_DIR = OUTPUT_DIR / "train"
TEST_DIR = OUTPUT_DIR / "test"

TRAIN_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(INPUT_DIR.glob("*.parquet"))

print("STARTING STRATIFIED TRAIN-TEST SPLIT")
print("=" * 65)

# First pass: collect target labels only
labels_list = []

for file in files:
    df = pd.read_parquet(file, columns=["isFraud"])
    labels_list.append(df["isFraud"].to_numpy(dtype=np.uint8))

labels = np.concatenate(labels_list)

total_records = len(labels)

print("Total records:", total_records)

# Create global row indexes
indices = np.arange(total_records)

# Stratified 80:20 split
train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Mark test rows for quick lookup
is_test = np.zeros(total_records, dtype=bool)
is_test[test_indices] = True

del labels_list, labels, indices
del train_indices, test_indices

# Second pass: save each Parquet chunk
position = 0
train_count = 0
test_count = 0

for file in files:

    df = pd.read_parquet(file)

    end_position = position + len(df)

    test_mask = is_test[position:end_position]

    train_df = df.loc[~test_mask]
    test_df = df.loc[test_mask]

    train_df.to_parquet(TRAIN_DIR / file.name, index=False)
    test_df.to_parquet(TEST_DIR / file.name, index=False)

    train_count += len(train_df)
    test_count += len(test_df)

    position = end_position

    print(f"Processed: {file.name}")

print("\n" + "=" * 65)
print("TRAIN-TEST SPLIT COMPLETED")
print("=" * 65)

print("Total records:", total_records)
print("Training records:", train_count)
print("Testing records:", test_count)

print("Training percentage:", round(train_count / total_records * 100, 2))
print("Testing percentage:", round(test_count / total_records * 100, 2))

print("\nOutput directory:", OUTPUT_DIR)
print("Training folder:", TRAIN_DIR)
print("Testing folder:", TEST_DIR)

print("\nTRAIN-TEST SPLIT STATUS:")

if train_count + test_count == total_records:
    print("PASSED")
else:
    print("CHECK REQUIRED")
    
print("\nTRAIN-TEST SPLIT PROCESS COMPLETED")