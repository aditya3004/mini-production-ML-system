
import pytest
import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app


@pytest.fixture(scope="module")
def client():
    """Start the FastAPI application and load the trained model."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_transaction():
    """
    Reconstruct the cleaned dataset while retaining original row indices.
    Select a transaction from the held-out test set.
    """

    original_data = pd.read_csv("data/creditcard.csv")

    # Reproduce Phase 1 duplicate removal while retaining original indices.
    cleaned_data = original_data.drop_duplicates(keep="first").copy()

    test_predictions = pd.read_csv(
        "artifacts/evaluation/test_predictions.csv"
    )

    original_index = int(
        test_predictions.iloc[0]["Original_Row_Index"]
    )

    # Retrieve the original record using its original CSV index.
    row = cleaned_data.loc[original_index]

    features = row.drop(labels=["Class"]).to_dict()

    return features


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_valid_prediction(client, sample_transaction):
    response = client.post(
        "/predict",
        json={"features": sample_transaction}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["FRAUD", "GENUINE"]
    assert 0 <= result["fraud_probability"] <= 1
    assert result["decision_threshold"] == pytest.approx(0.967)
    assert result["model_name"] == "XGBoost"

