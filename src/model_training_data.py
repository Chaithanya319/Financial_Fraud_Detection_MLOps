import pandas as pd
from pathlib import Path

TRAIN_DIR = Path("data/processed/scaled_data/train")

OUTPUT_DIR = Path("data/processed/model_training_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "balanced_training_data.parquet"

TARGET = "isFraud"

RANDOM_STATE = 42
FRAUD_TO_GENUINE_RATIO = 20

fraud_frames = []
genuine_sample_frames = []

total_genuine = 0
total_fraud = 0

print("=" * 65)
print("STARTING MODEL TRAINING DATA PREPARATION")
print("=" * 65)

train_files = sorted(TRAIN_DIR.glob("*.parquet"))

# PART 1: Collect all fraud records and sample genuine records
for file in train_files:

    df = pd.read_parquet(file)

    fraud_df = df[df[TARGET] == 1]
    genuine_df = df[df[TARGET] == 0]

    total_fraud += len(fraud_df)
    total_genuine += len(genuine_df)

    if not fraud_df.empty:
        fraud_frames.append(fraud_df)

    if not genuine_df.empty:
        genuine_sample_frames.append(
            genuine_df.sample(
                frac=0.026,
                random_state=RANDOM_STATE
            )
        )

    print("Processed:", file.name)

# PART 2: Combine sampled records
all_fraud = pd.concat(fraud_frames, ignore_index=True)

all_genuine_samples = pd.concat(
    genuine_sample_frames,
    ignore_index=True
)

# Select exactly 20 genuine records per fraud record
required_genuine = len(all_fraud) * FRAUD_TO_GENUINE_RATIO

if len(all_genuine_samples) < required_genuine:
    raise ValueError("Not enough genuine samples collected!")

selected_genuine = all_genuine_samples.sample(
    n=required_genuine,
    random_state=RANDOM_STATE
)

# PART 3: Combine and shuffle
training_data = pd.concat(
    [selected_genuine, all_fraud],
    ignore_index=True
)

training_data = training_data.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# PART 4: Save dataset
training_data.to_parquet(
    OUTPUT_FILE,
    index=False
)

# PART 5: Summary
print("\n" + "=" * 65)
print("MODEL TRAINING DATA PREPARATION COMPLETED")
print("=" * 65)

print("Original genuine records:", total_genuine)
print("Original fraud records:", total_fraud)

print("\nPrepared genuine records:", len(selected_genuine))
print("Prepared fraud records:", len(all_fraud))

print("Total training records:", len(training_data))
print("Number of features:", len(training_data.columns) - 1)

print("\nFinal class distribution:")
print(training_data[TARGET].value_counts())

print("\nOutput file:", OUTPUT_FILE)

print("\nDATA PREPARATION COMPLETED")
print("=" * 65)