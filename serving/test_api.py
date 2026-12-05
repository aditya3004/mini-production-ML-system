
"""
API INTEGRATION TEST
====================

Tests both correctly classified fraud and genuine
transactions using the frozen test predictions.

Verifies the running API against previously evaluated
test-set predictions.
"""

from pathlib import Path

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "cleaned_transactions.csv"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT / "artifacts" / "evaluation"
    / "test_predictions.csv"
)

API_URL = "http://127.0.0.1:8000/predict"


def main():

    df = pd.read_csv(DATA_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    # Select one correctly detected fraud and one
    # correctly classified genuine transaction.
    true_positive = predictions[
        (predictions["Actual_Class"] == 1) &
        (predictions["Predicted_Class"] == 1)
    ].iloc[0]

    true_negative = predictions[
        (predictions["Actual_Class"] == 0) &
        (predictions["Predicted_Class"] == 0)
    ].iloc[0]

    samples = {
        "Fraud detection test": true_positive,
        "Genuine detection test": true_negative
    }

    for test_name, prediction_row in samples.items():

        row_index = int(prediction_row["Original_Row_Index"])

        sample = df.iloc[row_index]

        payload = {
            "features": sample.drop("Class").to_dict()
        }

        response = requests.post(
            API_URL,
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        expected_prediction = (
            "FRAUD"
            if int(prediction_row["Predicted_Class"]) == 1
            else "GENUINE"
        )

        print(f"\n========== {test_name} ==========")

        print(f"Actual class: {int(sample['Class'])}")
        print(f"API prediction: {result['prediction']}")
        print(
            f"Fraud probability: "
            f"{result['fraud_probability']:.6f}"
        )
        print(f"Expected prediction: {expected_prediction}")

        assert result["prediction"] == expected_prediction, (
            "API prediction does not match offline prediction."
        )

        print("Result: PASS")

    print("\nBoth API integration tests passed.")


if __name__ == "__main__":
    main()

