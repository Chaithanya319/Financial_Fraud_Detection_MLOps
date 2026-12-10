import requests

MLFLOW_API_URL = "http://127.0.0.1:5001/invocations"


def predict_using_mlflow(transaction):

    payload = {
        "dataframe_records": [transaction]
    }

    try:
        response = requests.post(
            MLFLOW_API_URL,
            json=payload,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        return result["predictions"][0]

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"MLflow API connection failed: {error}"
        )