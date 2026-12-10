
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

TEST_DIR = Path("data/processed/scaled_data/test")

MODEL_DIR = Path("models")

REPORT_DIR = Path("reports")

PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000

KNN_TEST_SIZE = 100_000

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "XGBoost": "xgboost.pkl",
    "KNN": "knn.pkl"
}


# ============================================================
# LOAD TEST DATA
# ============================================================

print("=" * 70)
print("FINANCIAL FRAUD DETECTION - MODEL EVALUATION")
print("=" * 70)

print("\nLoading test dataset...")

test_files = sorted(TEST_DIR.glob("*.parquet"))

if not test_files:
    raise FileNotFoundError("No test Parquet files found!")

test_df = pd.concat(
    [pd.read_parquet(file) for file in test_files],
    ignore_index=True
)

X_test = test_df.drop(columns=["isFraud"])

y_test = test_df["isFraud"]

print("\nTEST DATASET INFORMATION")
print("-" * 70)

print("Dataset shape:", test_df.shape)
print("Total records:", len(test_df))
print("Total features:", X_test.shape[1])

print("\nClass distribution:")
print(y_test.value_counts())


# ============================================================
# MODEL EVALUATION
# ============================================================

evaluation_results = []

for model_name, filename in MODEL_FILES.items():

    print("\n" + "=" * 70)
    print("EVALUATING:", model_name)
    print("=" * 70)

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        print("Model not found:", model_path)
        continue

    print("\nLoading trained model...")

    bundle = joblib.load(model_path)

    preprocessor = bundle["preprocessor"]

    model = bundle["model"]

    # --------------------------------------------------------
    # KNN: STRATIFIED SAMPLE
    # --------------------------------------------------------

    if model_name == "KNN":

        print("\nUsing stratified test sample for KNN...")

        X_eval, _, y_eval, _ = train_test_split(
            X_test,
            y_test,
            train_size=KNN_TEST_SIZE,
            stratify=y_test,
            random_state=42
        )

        X_transformed = preprocessor.transform(X_eval)

        print("KNN test records:", len(X_eval))

        y_pred = model.predict(X_transformed)

        y_prob = model.predict_proba(X_transformed)[:, 1]

    # --------------------------------------------------------
    # OTHER MODELS: FULL TEST DATA
    # --------------------------------------------------------

    else:

        print("\nEvaluating on complete test dataset...")

        y_eval = y_test.to_numpy()

        predictions = []

        probabilities = []

        for start in range(0, len(X_test), CHUNK_SIZE):

            end = min(start + CHUNK_SIZE, len(X_test))

            X_chunk = X_test.iloc[start:end]

            X_transformed = preprocessor.transform(X_chunk)

            chunk_predictions = model.predict(X_transformed)

            chunk_probabilities = model.predict_proba(
                X_transformed
            )[:, 1]

            predictions.extend(chunk_predictions)

            probabilities.extend(chunk_probabilities)

            print(
                f"Processed {end:,} / {len(X_test):,} records"
            )

        y_pred = np.asarray(predictions)

        y_prob = np.asarray(probabilities)

    # --------------------------------------------------------
    # CALCULATE EVALUATION METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(y_eval, y_pred)

    precision = precision_score(
        y_eval,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_eval,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_eval,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(y_eval, y_prob)

    pr_auc = average_precision_score(y_eval, y_prob)

    cm = confusion_matrix(
        y_eval,
        y_pred,
        labels=[0, 1]
    )

    # --------------------------------------------------------
    # DISPLAY CONFUSION MATRIX
    # --------------------------------------------------------

    print("\nCONFUSION MATRIX")

    print(cm)

    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX AS PNG IMAGE
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        xticklabels=["Genuine", "Fraud"],
        yticklabels=["Genuine", "Fraud"],
        linewidths=0.5,
        annot_kws={"size": 13}
    )

    plt.title(
        f"{model_name} - Confusion Matrix",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Predicted Label", fontsize=12)

    plt.ylabel("Actual Label", fontsize=12)

    plt.tight_layout()

    plot_path = PLOT_DIR / (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nConfusion matrix image saved:", plot_path)

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_eval,
            y_pred,
            labels=[0, 1],
            target_names=["Genuine", "Fraud"],
            zero_division=0
        )
    )

    report_dict = classification_report(
        y_eval,
        y_pred,
        labels=[0, 1],
        target_names=["Genuine", "Fraud"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    report_path = REPORT_DIR / (
        model_name.lower().replace(" ", "_")
        + "_classification_report.csv"
    )

    report_df.to_csv(report_path)

    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    evaluation_results.append({

        "Model": model_name,

        "Evaluation_Records": len(y_eval),

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1_Score": f1,

        "ROC_AUC": roc_auc,

        "PR_AUC": pr_auc,

        "True_Negatives": cm[0, 0],

        "False_Positives": cm[0, 1],

        "False_Negatives": cm[1, 0],

        "True_Positives": cm[1, 1]

    })

    # --------------------------------------------------------
    # DISPLAY METRICS
    # --------------------------------------------------------

    print("\nMODEL EVALUATION METRICS")
    print("-" * 50)

    print("Accuracy:", round(accuracy, 6))

    print("Precision:", round(precision, 6))

    print("Recall:", round(recall, 6))

    print("F1 Score:", round(f1, 6))

    print("ROC-AUC:", round(roc_auc, 6))

    print("PR-AUC:", round(pr_auc, 6))

    print("\nEvaluation completed:", model_name)


# ============================================================
# SAVE FINAL MODEL COMPARISON RESULTS
# ============================================================

results_df = pd.DataFrame(evaluation_results)

results_path = REPORT_DIR / "model_evaluation_results.csv"

results_df.to_csv(
    results_path,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("FINAL MODEL EVALUATION RESULTS")

print("=" * 70)

if not results_df.empty:

    print(results_df.to_string(index=False))

print("\nEvaluation results saved:")
print(results_path)

print("\nConfusion matrix images saved in:")
print(PLOT_DIR)

print("\nClassification reports saved in:")
print(REPORT_DIR)

print("\n" + "=" * 70)

print("ALL MODEL EVALUATIONS COMPLETED")

print("=" * 70)
