
from pathlib import Path

import joblib
import pandas as pd


print("=" * 65)
print("BEST MODEL - PREDICTION VALIDATION")
print("=" * 65)

MODEL_PATH = Path("models/best_model.pkl")
TEST_DIR = Path("data/processed/scaled_data/test")
OUTPUT_DIR = Path("reports")

# 1. Load selected model
print("\nLoading selected model...")

bundle = joblib.load(MODEL_PATH)

preprocessor = bundle["preprocessor"]
model = bundle["model"]
feature_columns = bundle["feature_columns"]

print("Model loaded:", type(model).__name__)
print("Preprocessor loaded:", type(preprocessor).__name__)

# 2. Load a test dataset sample
print("\nLoading test transaction sample...")

parquet_files = sorted(TEST_DIR.glob("*.parquet"))

if not parquet_files:
    raise FileNotFoundError("No test Parquet files found.")

df = pd.read_parquet(parquet_files[0])

df = df.head(1000)

print("Sample shape:", df.shape)

# 3. Separate input features and actual labels
X = df[feature_columns]
y_actual = df["isFraud"]

# 4. Transform features
print("\nApplying preprocessing...")

X_transformed = preprocessor.transform(X)

print("Transformed shape:", X_transformed.shape)

# 5. Generate predictions
print("\nGenerating fraud predictions...")

predictions = model.predict(X_transformed)
probabilities = model.predict_proba(X_transformed)[:, 1]

# 6. Create prediction results
results = pd.DataFrame({
    "Actual_Fraud": y_actual.to_numpy(),
    "Predicted_Fraud": predictions,
    "Fraud_Probability": probabilities
})

results["Prediction_Result"] = results["Predicted_Fraud"].map({
    0: "Genuine",
    1: "Fraud"
})

# 7. Display results
print("\nPREDICTION SAMPLE")
print("-" * 65)

print(results.head(10).to_string(index=False))

# 8. Prediction summary
print("\nPREDICTION SUMMARY")
print("-" * 65)

print("Total transactions:", len(results))
print("Predicted genuine:", (predictions == 0).sum())
print("Predicted fraud:", (predictions == 1).sum())

print("\nActual genuine:", (y_actual == 0).sum())
print("Actual fraud:", (y_actual == 1).sum())

# 9. Save prediction results
output_path = OUTPUT_DIR / "sample_prediction_results.csv"

results.to_csv(output_path, index=False)

print("\nPrediction results saved:", output_path)

print("\nPREDICTION VALIDATION COMPLETED")
print("=" * 65)
