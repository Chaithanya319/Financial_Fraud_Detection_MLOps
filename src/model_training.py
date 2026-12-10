
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/processed/model_training_data/balanced_training_data.parquet"
)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 70)
print("FINANCIAL FRAUD DETECTION - MODEL TRAINING")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading training dataset...")

df = pd.read_parquet(DATA_PATH)

X = df.drop(columns=["isFraud"])
y = df["isFraud"]

print("\nDataset shape:", df.shape)
print("Training records:", len(df))
print("Input features:", X.shape[1])

print("\nClass distribution:")
print(y.value_counts())


# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.array([0, 1])

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y
)

class_weights = dict(zip(classes, weights))

print("\nClass weights:")
print(class_weights)


# ============================================================
# PREPROCESSING
# ============================================================

print("\nPreparing features...")

categorical_features = ["type"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

X_train = preprocessor.fit_transform(X)

print("Preprocessing completed!")
print("Transformed training shape:", X_train.shape)


# ============================================================
# DEFINE SIX ALGORITHMS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        class_weight=class_weights,
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_STATE
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight=class_weights,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight=class_weights,
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "Naive Bayes": GaussianNB(),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=20,
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        n_jobs=-1
    )
}


# ============================================================
# TRAIN ALL MODELS
# ============================================================

training_results = []

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print("TRAINING:", model_name)
    print("=" * 70)

    start_time = time.time()

    try:

        model.fit(X_train, y)

        training_time = time.time() - start_time

        model_filename = (
            model_name.lower()
            .replace(" ", "_")
            + ".pkl"
        )

        model_path = MODEL_DIR / model_filename

        joblib.dump(
            {
                "preprocessor": preprocessor,
                "model": model,
                "feature_columns": list(X.columns)
            },
            model_path
        )

        print("\nTraining completed!")
        print("Training time:", round(training_time, 2), "seconds")
        print("Model saved:", model_path)

        training_results.append({
            "Model": model_name,
            "Training_Time_Seconds": round(training_time, 2),
            "Status": "Success",
            "Model_Path": str(model_path)
        })

    except Exception as error:

        print("\nTraining failed!")
        print("Error:", error)

        training_results.append({
            "Model": model_name,
            "Training_Time_Seconds": None,
            "Status": "Failed",
            "Model_Path": None
        })


# ============================================================
# SAVE TRAINING SUMMARY
# ============================================================

results_df = pd.DataFrame(training_results)

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    REPORT_DIR / "model_training_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("MODEL TRAINING SUMMARY")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nTraining summary saved:")
print("reports/model_training_summary.csv")

print("\n" + "=" * 70)
print("ALL MODEL TRAINING PROCESSES COMPLETED")
print("=" * 70)
