import pandas as pd
from pathlib import Path

SCORE_FILE = Path(
    "data/processed/feature_selection/feature_scores.csv"
)

print("=" * 60)
print("FEATURE SELECTION VALIDATION")
print("=" * 60)

if not SCORE_FILE.exists():
    raise FileNotFoundError("Feature score file not found!")

df = pd.read_csv(SCORE_FILE)

print("\nTotal features ranked:", len(df))
print("Required columns:", list(df.columns))

if len(df) != 13:
    raise ValueError("Expected 13 numerical features!")

if df["Feature"].nunique() != 13:
    raise ValueError("Duplicate feature names detected!")

if df["F_Score"].isna().any():
    raise ValueError("Missing feature scores detected!")

if not df["F_Score"].is_monotonic_decreasing:
    raise ValueError("Feature scores are not correctly ranked!")

print("\nFeature ranking: PASSED")
print("Feature scores: VALID")
print("Duplicate features: NONE")
print("Missing scores: NONE")

print("\nFEATURE SELECTION VALIDATION: PASSED")

print("=" * 60)
print("VALIDATION COMPLETED")
print("=" * 60)