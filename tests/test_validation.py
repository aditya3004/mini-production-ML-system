"""
Robustness testing
============================

Now we'll test whether the API handles invalid requests safely.

We'll add tests for:
- Missing transaction features.
- Unexpected feature names.
- Non-numeric values.
- Boolean values instead of numeric values.
- Empty request payloads.
- Extreme but finite numerical values.

These tests are particularly important in a production ML system: invalid inputs 
must not silently produce misleading fraud predictions.

"""
import pytest
import pandas as pd
from fastapi.testclient import TestClient

from serving.app import app


@pytest.fixture(scope="module")
def client():
    """Start the application and load the trained model."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def valid_features():
    """Retrieve a valid transaction from the held-out test dataset."""
    original_data = pd.read_csv("data/creditcard.csv")

    # Reproduce the exact duplicate-removal operation from Phase 1.
    cleaned_data = original_data.drop_duplicates(keep="first")

    predictions = pd.read_csv(
        "artifacts/evaluation/test_predictions.csv"
    )

    original_index = int(
        predictions.iloc[0]["Original_Row_Index"]
    )

    row = cleaned_data.loc[original_index]

    return row.drop(labels=["Class"]).to_dict()


def test_missing_feature_rejected(client, valid_features):
    """The API must reject a request with a missing feature."""
    invalid_features = valid_features.copy()
    invalid_features.pop("Amount")

    response = client.post(
        "/predict",
        json={"features": invalid_features}
    )

    assert response.status_code == 422


def test_unexpected_feature_rejected(client, valid_features):
    """The API must reject unexpected feature names."""
    invalid_features = valid_features.copy()
    invalid_features["Unexpected_Feature"] = 100

    response = client.post(
        "/predict",
        json={"features": invalid_features}
    )

    assert response.status_code == 422


def test_non_numeric_value_rejected(client, valid_features):
    """The API must reject string values in numeric features."""
    invalid_features = valid_features.copy()
    invalid_features["Amount"] = "not_a_number"

    response = client.post(
        "/predict",
        json={"features": invalid_features}
    )

    assert response.status_code == 422


def test_boolean_value_rejected(client, valid_features):
    """Boolean values must not be accepted as numeric features."""
    invalid_features = valid_features.copy()
    invalid_features["Amount"] = True

    response = client.post(
        "/predict",
        json={"features": invalid_features}
    )

    assert response.status_code == 422


def test_empty_payload_rejected(client):
    """An empty request body must be rejected."""
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_empty_features_rejected(client):
    """An empty feature dictionary must be rejected."""
    response = client.post(
        "/predict",
        json={"features": {}}
    )

    assert response.status_code == 422


def test_extreme_finite_values_handled(client, valid_features):
    """
    Extremely large but finite values should not crash the API.
    The API should return a valid prediction response.
    """
    extreme_features = valid_features.copy()
    extreme_features["Amount"] = 1_000_000_000.0

    response = client.post(
        "/predict",
        json={"features": extreme_features}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["FRAUD", "GENUINE"]
    assert 0 <= result["fraud_probability"] <= 1
