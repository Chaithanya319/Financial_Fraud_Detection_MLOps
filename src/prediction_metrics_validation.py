
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("=" * 65)
print("PREDICTION METRICS VALIDATION")
print("=" * 65)

# Load saved predictions
file_path = Path("reports/sample_prediction_results.csv")
df = pd.read_csv(file_path)

y_actual = df["Actual_Fraud"]
y_predicted = df["Predicted_Fraud"]

# Confusion matrix
cm = confusion_matrix(y_actual, y_predicted)

print("\nCONFUSION MATRIX")
print("-" * 65)
print(cm)

# Metrics
print("\nCLASSIFICATION METRICS")
print("-" * 65)

print("Accuracy:", round(accuracy_score(y_actual, y_predicted), 4))
print("Precision:", round(precision_score(y_actual, y_predicted, zero_division=0), 4))
print("Recall:", round(recall_score(y_actual, y_predicted, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_actual, y_predicted, zero_division=0), 4))

# Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 65)

print(
    classification_report(
        y_actual,
        y_predicted,
        labels=[0, 1],
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )
)

print("\nVALIDATION COMPLETED")
print("=" * 65)