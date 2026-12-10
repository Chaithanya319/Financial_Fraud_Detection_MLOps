from pathlib import Path

# Project Root Directory
ROOT_DIR = Path(__file__).resolve().parent

# Dataset Configuration
DATASET_NAME = "PS_20174392719_1491204439457_log.csv"

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / DATASET_NAME
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
EXTERNAL_DATA_DIR = ROOT_DIR / "data" / "external"

# Project Directories
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
PLOT_DIR = REPORT_DIR / "plots"
LOG_DIR = ROOT_DIR / "logs"
APP_DIR = ROOT_DIR / "app"

# Target Column
TARGET_COLUMN = "isFraud"

# Dataset Information
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Fraud Detection Classes
CLASS_LABELS = {
    0: "Genuine Transaction",
    1: "Fraudulent Transaction"
}