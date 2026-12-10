
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TRAIN_DIR = Path("data/processed/scaled_data/train")
TEST_DIR = Path("data/processed/scaled_data/test")

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

SAMPLE_PER_FILE = 2000
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "origBalanceChange",
    "destBalanceChange",
    "errorBalanceOrig",
    "errorBalanceDest",
    "logAmount",
    "amountToOrigBalance",
    "amountToDestBalance"
]

CATEGORICAL_FEATURES = ["type"]


# --------------------------------------------------
# LOAD SAMPLED DATA
# --------------------------------------------------

def load_sample(directory):

    files = sorted(directory.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {directory}"
        )

    samples = []

    for file in files:

        df = pd.read_parquet(file)

        sample = df.sample(
            n=min(SAMPLE_PER_FILE, len(df)),
            random_state=RANDOM_STATE
        )

        samples.append(sample)

    return pd.concat(samples, ignore_index=True)


# --------------------------------------------------
# START DRIFT DETECTION
# --------------------------------------------------

print("=" * 70)
print("FINANCIAL FRAUD DETECTION - DATA DRIFT DETECTION")
print("=" * 70)

print("\nLoading reference training data...")

reference_data = load_sample(TRAIN_DIR)

print("Reference sample shape:", reference_data.shape)

print("\nLoading current test data...")

current_data = load_sample(TEST_DIR)

print("Current sample shape:", current_data.shape)


# --------------------------------------------------
# NUMERICAL DRIFT DETECTION
# --------------------------------------------------

results = []

print("\nNUMERICAL FEATURE DRIFT ANALYSIS")
print("-" * 70)

for feature in NUMERIC_FEATURES:

    reference = reference_data[feature].dropna()
    current = current_data[feature].dropna()

    statistic, p_value = ks_2samp(
        reference,
        current
    )

    drift_status = (
        "DRIFT DETECTED"
        if p_value < 0.05
        else "NO SIGNIFICANT DRIFT"
    )

    results.append({
        "Feature": feature,
        "Test": "Kolmogorov-Smirnov",
        "Statistic": statistic,
        "P_Value": p_value,
        "Drift_Status": drift_status
    })

    print(
        f"{feature:25} "
        f"KS Statistic: {statistic:.6f} "
        f"P-value: {p_value:.6f} "
        f"{drift_status}"
    )


# --------------------------------------------------
# CATEGORICAL DRIFT DETECTION
# --------------------------------------------------

print("\nCATEGORICAL FEATURE DRIFT ANALYSIS")
print("-" * 70)

for feature in CATEGORICAL_FEATURES:

    reference_counts = (
        reference_data[feature].value_counts()
    )

    current_counts = (
        current_data[feature].value_counts()
    )

    comparison = pd.concat(
        [reference_counts, current_counts],
        axis=1
    ).fillna(0)

    comparison.columns = ["Reference", "Current"]

    statistic, p_value, _, _ = chi2_contingency(
        comparison.T
    )

    drift_status = (
        "DRIFT DETECTED"
        if p_value < 0.05
        else "NO SIGNIFICANT DRIFT"
    )

    results.append({
        "Feature": feature,
        "Test": "Chi-Square",
        "Statistic": statistic,
        "P_Value": p_value,
        "Drift_Status": drift_status
    })

    print(
        f"{feature:25} "
        f"Chi-square: {statistic:.6f} "
        f"P-value: {p_value:.6f} "
        f"{drift_status}"
    )


# --------------------------------------------------
# SAVE DRIFT REPORT
# --------------------------------------------------

report = pd.DataFrame(results)

output_path = REPORT_DIR / "data_drift_report.csv"

report.to_csv(output_path, index=False)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

drift_count = (
    report["Drift_Status"] == "DRIFT DETECTED"
).sum()

total_features = len(report)

print("\n" + "=" * 70)
print("DATA DRIFT DETECTION SUMMARY")
print("=" * 70)

print("Total features analyzed:", total_features)
print("Features with detected drift:", drift_count)
print(
    "Features without significant drift:",
    total_features - drift_count
)

print("\nDrift report saved:", output_path)

print("\nDATA DRIFT DETECTION COMPLETED")
print("=" * 70)
