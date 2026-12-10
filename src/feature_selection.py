import pandas as pd
import numpy as np

from pathlib import Path

TRAIN_DIR = Path("data/processed/scaled_data/train")
OUTPUT_DIR = Path("data/processed/feature_selection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "feature_scores.csv"

TARGET = "isFraud"

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "origBalanceChange",
    "destBalanceChange",
    "errorBalanceOrig",
    "errorBalanceDest",
    "logAmount",
    "amountToOrigBalance",
    "amountToDestBalance"
]

# Initialize statistics for both classes
stats = {
    0: {"count": 0, "sum": np.zeros(len(NUMERIC_FEATURES)),
        "sum_sq": np.zeros(len(NUMERIC_FEATURES))},
    1: {"count": 0, "sum": np.zeros(len(NUMERIC_FEATURES)),
        "sum_sq": np.zeros(len(NUMERIC_FEATURES))}
}

train_files = sorted(TRAIN_DIR.glob("*.parquet"))

print("=" * 65)
print("STARTING FEATURE SELECTION")
print("=" * 65)

# Process training data in batches
for file in train_files:

    df = pd.read_parquet(
        file,
        columns=NUMERIC_FEATURES + [TARGET]
    )

    for label in [0, 1]:

        class_data = df[df[TARGET] == label][NUMERIC_FEATURES]

        if len(class_data) == 0:
            continue

        values = class_data.to_numpy(dtype=np.float64)

        stats[label]["count"] += len(values)
        stats[label]["sum"] += values.sum(axis=0)
        stats[label]["sum_sq"] += np.square(values).sum(axis=0)

    print("Processed:", file.name)

# Calculate ANOVA F-scores
n0 = stats[0]["count"]
n1 = stats[1]["count"]

total = n0 + n1

mean0 = stats[0]["sum"] / n0
mean1 = stats[1]["sum"] / n1

sum0 = stats[0]["sum"]
sum1 = stats[1]["sum"]

sum_sq0 = stats[0]["sum_sq"]
sum_sq1 = stats[1]["sum_sq"]

grand_mean = (sum0 + sum1) / total

between = (
    n0 * np.square(mean0 - grand_mean)
    + n1 * np.square(mean1 - grand_mean)
)

within = (
    sum_sq0 - np.square(sum0) / n0
    + sum_sq1 - np.square(sum1) / n1
)

f_scores = (between / 1) / (within / (total - 2))

# Create feature ranking
results = pd.DataFrame({
    "Feature": NUMERIC_FEATURES,
    "F_Score": f_scores
})

results = results.replace([np.inf, -np.inf], np.nan)
results = results.dropna(subset=["F_Score"])
results = results.sort_values(
    by="F_Score",
    ascending=False
).reset_index(drop=True)

results["Rank"] = range(1, len(results) + 1)

results = results[["Rank", "Feature", "F_Score"]]

# Save results
results.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("FEATURE SELECTION RESULTS")
print("=" * 65)

print(results.to_string(index=False))

print("\nTraining genuine records:", n0)
print("Training fraud records:", n1)
print("Features evaluated:", len(NUMERIC_FEATURES))

print("\nResults saved at:", OUTPUT_FILE)

print("\nFEATURE SELECTION COMPLETED")
print("=" * 65)