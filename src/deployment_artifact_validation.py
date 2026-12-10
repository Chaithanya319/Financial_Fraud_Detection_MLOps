
from pathlib import Path
import joblib
import json

print("=" * 65)
print("DEPLOYMENT ARTIFACT VALIDATION")
print("=" * 65)

# Model
model_path = Path("models/best_model.pkl")
bundle = joblib.load(model_path)

print("\n1. BEST MODEL")
print("-" * 65)
print("Algorithm:", type(bundle["model"]).__name__)
print("Preprocessor:", type(bundle["preprocessor"]).__name__)

# Expected features
print("\n2. EXPECTED INPUT FEATURES")
print("-" * 65)

for index, feature in enumerate(bundle["feature_columns"], start=1):
    print(f"{index}. {feature}")

# Scaler
scaler_path = Path("models/standard_scaler.pkl")

print("\n3. SCALER")
print("-" * 65)

if scaler_path.exists():
    scaler = joblib.load(scaler_path)
    print("Scaler:", type(scaler).__name__)
    print("Number of scaled features:", len(scaler.feature_names_in_))
    print("Scaler feature names:")
    print(list(scaler.feature_names_in_))
else:
    print("Scaler file not found!")

# Model selection report
print("\n4. MODEL SELECTION REPORT")
print("-" * 65)

report_path = Path("reports/best_model_selection.json")

with open(report_path, "r") as file:
    report = json.load(file)

print(json.dumps(report, indent=4))

print("\n5. DEPLOYMENT FILE VALIDATION")
print("-" * 65)

required_files = [
    model_path,
    scaler_path,
    report_path
]

for path in required_files:
    print(f"{path}: {'FOUND' if path.exists() else 'MISSING'}")

print("\nDEPLOYMENT ARTIFACT VALIDATION COMPLETED")
print("=" * 65)
