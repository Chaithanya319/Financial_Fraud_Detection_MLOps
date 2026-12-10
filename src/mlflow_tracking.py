
from pathlib import Path

import mlflow
import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path.cwd()

REPORT_DIR = PROJECT_DIR / "reports"
PLOT_DIR = REPORT_DIR / "plots"
MODEL_DIR = PROJECT_DIR / "models"

RESULTS_FILE = REPORT_DIR / "model_evaluation_results.csv"

EXPERIMENT_NAME = "Financial_Fraud_Detection"

# Local MLflow tracking
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(EXPERIMENT_NAME)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "Naive Bayes": "naive_bayes.pkl",
    "XGBoost": "xgboost.pkl",
    "KNN": "knn.pkl"
}


# --------------------------------------------------
# LOAD EVALUATION RESULTS
# --------------------------------------------------

print("=" * 70)
print("MLFLOW EXPERIMENT TRACKING")
print("=" * 70)

df = pd.read_csv(RESULTS_FILE)

print("\nEvaluation results loaded:", len(df))


# --------------------------------------------------
# METRICS
# --------------------------------------------------

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "PR_AUC"
]


# --------------------------------------------------
# LOG EACH MODEL
# --------------------------------------------------

for _, row in df.iterrows():

    model_name = row["Model"]

    print("\nTracking:", model_name)

    with mlflow.start_run(run_name=model_name):

        # Parameters
        mlflow.log_param("algorithm", model_name)
        mlflow.log_param(
            "evaluation_records",
            int(row["Evaluation_Records"])
        )

        mlflow.log_param(
            "training_records",
            137970
        )

        mlflow.log_param(
            "training_strategy",
            "20:1 genuine-to-fraud undersampling"
        )

        mlflow.log_param(
            "evaluation_type",
            "stratified sample" if model_name == "KNN"
            else "full test dataset"
        )

        # Evaluation metrics
        for metric in METRICS:

            if metric in df.columns and pd.notna(row[metric]):

                mlflow.log_metric(
                    metric.lower(),
                    float(row[metric])
                )

        # Confusion matrix counts
        for metric in [
            "True_Positives",
            "False_Positives",
            "True_Negatives",
            "False_Negatives"
        ]:

            if metric in df.columns and pd.notna(row[metric]):

                mlflow.log_metric(
                    metric.lower(),
                    float(row[metric])
                )

        # Log trained model artifact
        model_path = MODEL_DIR / MODEL_FILES[model_name]

        if model_path.exists():
            mlflow.log_artifact(
                str(model_path),
                artifact_path="model_artifacts"
            )

        # Log confusion matrix image
        plot_name = (
            model_name.lower().replace(" ", "_")
            + "_confusion_matrix.png"
        )

        plot_path = PLOT_DIR / plot_name

        if plot_path.exists():
            mlflow.log_artifact(
                str(plot_path),
                artifact_path="confusion_matrices"
            )

        print("Metrics and artifacts logged successfully.")


# --------------------------------------------------
# LOG BEST MODEL INFORMATION
# --------------------------------------------------

best_model_report = REPORT_DIR / "best_model_selection.json"

if best_model_report.exists():

    with mlflow.start_run(run_name="Best_Model_Selection"):

        mlflow.log_param("selected_model", "XGBoost")

        mlflow.log_artifact(
            str(best_model_report),
            artifact_path="model_selection"
        )

        mlflow.log_artifact(
            str(REPORT_DIR / "model_comparison.csv"),
            artifact_path="model_comparison"
        )

        mlflow.log_artifact(
            str(MODEL_DIR / "best_model.pkl"),
            artifact_path="selected_model"
        )

        print("\nBest model information logged.")


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\n" + "=" * 70)
print("MLFLOW TRACKING COMPLETED")
print("=" * 70)

print("Experiment:", EXPERIMENT_NAME)
print("Tracking directory:", PROJECT_DIR / "mlruns")
print("Total model runs:", len(df))
print("Best model: XGBoost")
