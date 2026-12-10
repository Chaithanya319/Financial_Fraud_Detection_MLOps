
from pathlib import Path
import joblib
import json
import shutil

print("=" * 65)
print("FINANCIAL FRAUD DETECTION - BEST MODEL SELECTION")
print("=" * 65)

MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

# Selected model
selected_model = "XGBoost"

source_path = MODEL_DIR / "xgboost.pkl"
best_model_path = MODEL_DIR / "best_model.pkl"

# Validate model
if not source_path.exists():
    raise FileNotFoundError(f"Model not found: {source_path}")

# Copy the complete model bundle, including preprocessing
shutil.copy2(source_path, best_model_path)

# Load and validate saved model
model_bundle = joblib.load(best_model_path)

print("\nSELECTED MODEL:", selected_model)
print("Preprocessor:", type(model_bundle["preprocessor"]).__name__)
print("Algorithm:", type(model_bundle["model"]).__name__)
print("Input features:", len(model_bundle["feature_columns"]))

# Save model selection information
selection_info = {
    "selected_model": selected_model,
    "model_file": str(best_model_path),
    "precision": 0.934473,
    "recall": 0.998174,
    "f1_score": 0.965274,
    "roc_auc": 0.999803,
    "pr_auc": 0.998689,
    "selection_reason": "Highest F1 score among models evaluated on the full test dataset"
}

with open(REPORT_DIR / "best_model_selection.json", "w") as file:
    json.dump(selection_info, file, indent=4)

print("\nBEST MODEL SAVED:", best_model_path)
print("SELECTION REPORT: reports/best_model_selection.json")

print("\nMODEL SELECTION COMPLETED")
print("=" * 65)
