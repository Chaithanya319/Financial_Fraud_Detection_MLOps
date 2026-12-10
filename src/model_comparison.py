
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

RESULTS_PATH = Path("reports/model_evaluation_results.csv")
REPORT_DIR = Path("reports")
PLOT_DIR = REPORT_DIR / "plots"

REPORT_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD EVALUATION RESULTS
# --------------------------------------------------

print("=" * 70)
print("FINANCIAL FRAUD DETECTION - MODEL COMPARISON")
print("=" * 70)

df = pd.read_csv(RESULTS_PATH)

print("\nLoaded evaluation results:")
print(df[["Model", "Evaluation_Records"]])


# --------------------------------------------------
# SEPARATE FULL TEST RESULTS
# --------------------------------------------------

full_test = df[df["Evaluation_Records"] == df["Evaluation_Records"].max()].copy()

print("\nComparing models evaluated on the full test dataset.")


# --------------------------------------------------
# SORT MODELS BY F1 SCORE
# --------------------------------------------------

comparison = full_test.sort_values(
    by="F1_Score",
    ascending=False
).reset_index(drop=True)

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL RANKING")
print("-" * 70)

print(
    comparison[
        ["Model", "Accuracy", "Precision", "Recall",
         "F1_Score", "ROC_AUC", "PR_AUC"]
    ].to_string(index=False)
)


# --------------------------------------------------
# BEST MODEL
# --------------------------------------------------

best_model = comparison.iloc[0]

print("\nBEST MODEL")
print("-" * 70)
print("Model:", best_model["Model"])
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1 Score:", round(best_model["F1_Score"], 4))
print("ROC-AUC:", round(best_model["ROC_AUC"], 4))
print("PR-AUC:", round(best_model["PR_AUC"], 4))


# --------------------------------------------------
# METRIC COMPARISON CHART
# --------------------------------------------------

metrics = [
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "PR_AUC"
]

chart_data = comparison.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(14, 7))

sns.barplot(
    data=chart_data,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Machine Learning Model Performance Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.xticks(rotation=20)
plt.ylim(0, 1.05)
plt.legend(title="Evaluation Metrics")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "model_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# FRAUD DETECTION COMPARISON
# --------------------------------------------------

fraud_comparison = comparison[
    ["Model", "False_Positives",
     "False_Negatives", "True_Positives"]
]

print("\nFRAUD DETECTION COMPARISON")
print("-" * 70)
print(fraud_comparison.to_string(index=False))


# --------------------------------------------------
# SAVE COMPLETION
# --------------------------------------------------

print("\nFILES SAVED")
print("-" * 70)
print("Comparison CSV: reports/model_comparison.csv")
print("Performance chart: reports/plots/model_performance_comparison.png")

print("\nMODEL COMPARISON COMPLETED")
print("=" * 70)