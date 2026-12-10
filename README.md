# Financial Fraud Detection Using Machine Learning and MLOps

## Project Overview

An end-to-end Financial Fraud Detection system built using Machine Learning and MLOps practices.

The system predicts whether financial transactions are fraudulent or genuine using XGBoost and provides an interactive Streamlit application integrated with an MLflow REST API.

## Dataset

- Dataset: PaySim Financial Transaction Dataset
- Total Records: 6,362,620
- Genuine Transactions: 6,354,407
- Fraudulent Transactions: 8,213
- Target Column: `isFraud`

The dataset is highly imbalanced, with fraudulent transactions representing approximately 0.129% of all records.

## Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors
5. Gaussian Naive Bayes
6. XGBoost

## Best Model: XGBoost

| Metric | Score |
|---|---:|
| Precision | 93.45% |
| Recall | 99.82% |
| F1-Score | 96.53% |
| ROC-AUC | 99.98% |
| PR-AUC | 99.87% |

These results were obtained on the held-out test dataset.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- MLflow
- Streamlit
- Matplotlib
- Seaborn
- DVC

## MLOps Workflow

1. Data Ingestion
2. Data Validation
3. Exploratory Data Analysis
4. Feature Engineering
5. Data Preprocessing
6. Feature Scaling
7. Feature Selection
8. Model Training
9. Model Evaluation
10. Model Comparison
11. MLflow Experiment Tracking
12. MLflow Model Registry
13. MLflow Model Serving
14. REST API Integration
15. Prediction Logging
16. Prediction Monitoring
17. Streamlit Dashboard

## Application Features

- Interactive transaction input
- Fraud and genuine prediction
- Fraud probability display
- MLflow REST API integration
- Prediction logging
- Prediction monitoring dashboard
- Fraud versus genuine visualization
- Prediction activity chart

## Project Structure

```text
Financial_Fraud_Detection_MLOps/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│   ├── best_model.pkl
│   ├── xgboost.pkl
│   ├── random_forest.pkl
│   └── other trained models
│
├── notebooks/
│
├── reports/
│   └── plots/
│
├── src/
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── mlflow_tracking.py
│   ├── mlflow_model_registry.py
│   ├── mlflow_api_client.py
│   ├── prediction_logger.py
│   └── prediction_monitoring.py
│
├── config.py
├── params.yaml
├── requirements.txt
├── .gitignore
└── README.md
```
## Project Execution

### 1. Clone the Repository

```powershell
git clone https://github.com/Chaithanya319/Financial_Fraud_Detection_MLOps.git
```

### 2. Create Virtual Environment

```powershell
python -m venv venv
```

### 3. Activate Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 5. Start MLflow Model Serving

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
python -m mlflow models serve --model-uri "models:/Financial_Fraud_Detection_XGBoost/1" --host 127.0.0.1 --port 5001 --env-manager local
```

### 6. Start Streamlit Application

Open another terminal and run:

```powershell
streamlit run app/streamlit_app.py
```

Note: The trained model artifacts and MLflow registry must be available for serving. The original PaySim dataset is not included in this GitHub repository because of its size. MLflow registry metadata is also maintained locally.

## Project Results

The XGBoost model achieved an F1-score of approximately 96.53% and recall of approximately 99.82% on the held-out test dataset.

The project demonstrates an end-to-end machine learning workflow with experiment tracking, model registration, REST API serving, prediction logging, and monitoring.

## Disclaimer

PaySim is a synthetic financial transaction dataset. Model performance on this dataset does not guarantee equivalent performance on real-world financial transactions.
