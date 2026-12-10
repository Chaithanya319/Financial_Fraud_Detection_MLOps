import pandas as pd
import json

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

TRAIN_DIR = Path("data/processed/scaled_data/train")

OUTPUT_DIR = Path("models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "class_weights.json"

TARGET = "isFraud"

class_counts = {0: 0, 1: 0}

print("=" * 65)
print("STARTING CLASS IMBALANCE ANALYSIS")
print("=" * 65)

train_files = sorted(TRAIN_DIR.glob("*.parquet"))

for file in train_files:

    df = pd.read_parquet(file, columns=[TARGET])

    counts = df[TARGET].value_counts()

    for label in [0, 1]:
        class_counts[label] += int(counts.get(label, 0))

    print("Processed:", file.name)

import numpy as np

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=np.array(
        [0] * class_counts[0] + [1] * class_counts[1]
    )
)

class_weights = {
    str(label): float(weight)
    for label, weight in zip(classes, weights)
}

with open(OUTPUT_FILE, "w") as file:
    json.dump(class_weights, file, indent=4)

total = sum(class_counts.values())

print("\nCLASS DISTRIBUTION")
print("Genuine transactions:", class_counts[0])
print("Fraudulent transactions:", class_counts[1])
print("Total transactions:", total)

print("\nCLASS WEIGHTS")
print(class_weights)

print("\nSaved at:", OUTPUT_FILE)

print("\nCLASS IMBALANCE HANDLING COMPLETED")
print("=" * 65)