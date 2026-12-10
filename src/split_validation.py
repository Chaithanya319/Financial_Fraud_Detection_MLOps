import pandas as pd
from pathlib import Path

TRAIN_DIR = Path("data/processed/split_data/train")
TEST_DIR = Path("data/processed/split_data/test")

def check_distribution(directory):

    files = sorted(directory.glob("*.parquet"))

    counts = {0: 0, 1: 0}
    total = 0

    for file in files:

        df = pd.read_parquet(file, columns=["isFraud"])

        values = df["isFraud"].value_counts()

        counts[0] += int(values.get(0, 0))
        counts[1] += int(values.get(1, 0))

        total += len(df)

    return total, counts

print("STARTING TRAIN-TEST SPLIT VALIDATION")
print("=" * 65)

train_total, train_counts = check_distribution(TRAIN_DIR)
test_total, test_counts = check_distribution(TEST_DIR)

print("\nTRAINING DATA")
print("Total:", train_total)
print("Genuine:", train_counts[0])
print("Fraud:", train_counts[1])
print("Fraud Percentage:", round(train_counts[1] / train_total * 100, 6))

print("\nTESTING DATA")
print("Total:", test_total)
print("Genuine:", test_counts[0])
print("Fraud:", test_counts[1])
print("Fraud Percentage:", round(test_counts[1] / test_total * 100, 6))

print("\n" + "=" * 65)

if (
    train_total == 5090096
    and test_total == 1272524
    and train_counts[0] + test_counts[0] == 6354407
    and train_counts[1] + test_counts[1] == 8213
):
    print("TRAIN-TEST SPLIT VALIDATION: PASSED")
else:
    print("TRAIN-TEST SPLIT VALIDATION: CHECK REQUIRED")

print("\nVALIDATION COMPLETED")