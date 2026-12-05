
"""
FINAL MODEL EVALUATION
======================
Phase 2: Model Engineering

Responsibilities:
1. Load the serialized production model.
2. Load the untouched test partition.
3. Generate fraud probabilities and predictions.
4. Calculate final classification metrics.
5. Generate confusion matrix, PR curve and ROC curve.
6. Measure batch inference execution time.
7. Save evaluation metrics and prediction outputs.

IMPORTANT:
- No model training is performed here.
- No preprocessing is fitted here.
- No threshold tuning is performed here.
- The threshold is inherited from model selection in train.py.
- Test data is used exclusively for final evaluation.
"""

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
EVALUATION_DIR = ARTIFACT_DIR / "evaluation"

TARGET = "Class"

MODEL_PATH = ARTIFACT_DIR / "fraud_detection_pipeline.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"


# Create evaluation output directory
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD SERIALIZED MODEL AND METADATA
# =========================================================

def load_model():
    """
    Load the fitted model pipeline and its selected threshold.

    No fitting or retraining takes place.
    """

    print("\n========== LOADING MODEL ARTIFACT ==========")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Serialized model not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    # Load fitted pipeline and decision threshold
    model_artifact = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    model = model_artifact["pipeline"]

    threshold = float(model_artifact["threshold"])

    # Verify threshold consistency
    metadata_threshold = float(
        metadata["decision_threshold"]
    )

    if not np.isclose(threshold, metadata_threshold):
        raise ValueError(
            "Threshold mismatch between model artifact "
            "and model metadata."
        )

    print(f"Selected model : {metadata['selected_model']}")
    print(f"Decision threshold : {threshold:.4f}")

    print("Serialized model loaded successfully.")

    return model, threshold, metadata


# =========================================================
# 3. LOAD UNTOUCHED TEST PARTITION
# =========================================================

def load_test_data():
    """
    Reconstruct the test partition using the frozen
    Phase 1 test indices.

    Training and validation data are not used here.
    """

    print("\n========== LOADING TEST DATA ==========")

    data_path = PROCESSED_DIR / "cleaned_transactions.csv"
    test_index_path = PROCESSED_DIR / "test_indices.npy"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {data_path}"
        )

    if not test_index_path.exists():
        raise FileNotFoundError(
            f"Test indices not found: {test_index_path}"
        )

    df = pd.read_csv(data_path)

    test_indices = np.load(test_index_path)

    if TARGET not in df.columns:
        raise ValueError("Target column is missing.")

    if len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("Duplicate test indices detected.")

    if (
        len(test_indices) == 0
        or test_indices.min() < 0
        or test_indices.max() >= len(df)
    ):
        raise ValueError("Invalid test indices.")

    # Extract untouched test partition
    test_df = df.iloc[test_indices]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET].astype(int)

    if y_test.nunique() != 2:
        raise ValueError(
            "Test partition must contain both target classes."
        )

    print(f"Test records : {len(X_test):,}")
    print(f"Fraud cases  : {int(y_test.sum()):,}")
    print(f"Genuine cases: {int((y_test == 0).sum()):,}")

    print("Test partition loaded successfully.")

    return X_test, y_test, test_indices


# =========================================================
# 4. GENERATE PREDICTIONS
# =========================================================

def generate_predictions(model, threshold, X_test):
    """
    Generate fraud probabilities and binary predictions.

    The previously selected validation threshold is applied
    without any further optimization.
    """

    print("\n========== GENERATING PREDICTIONS ==========")

    start_time = time.perf_counter()

    # Generate probability of fraud (Class = 1)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Apply frozen decision threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    end_time = time.perf_counter()

    inference_time = end_time - start_time

    print("Predictions generated successfully.")

    print(f"Batch inference time : {inference_time:.6f} seconds")

    if inference_time > 0:
        print(
            f"Batch throughput : "
            f"{len(X_test) / inference_time:,.2f} records/second"
        )

    return probabilities, predictions, inference_time


# =========================================================
# 5. CALCULATE FINAL EVALUATION METRICS
# =========================================================

def calculate_metrics(
    y_test,
    probabilities,
    predictions,
    threshold,
    inference_time,
    model_name
):
    """
    Calculate final classification metrics on test data.

    Average Precision (AP) is used as the primary
    precision-recall performance metric.
    """

    print("\n========== FINAL TEST METRICS ==========")

    metrics = {

        "Model": model_name,

        "Test_Records": int(len(y_test)),

        "Fraud_Records": int(y_test.sum()),

        "Fraud_Prevalence": float(y_test.mean()),

        "PR_AUC_Average_Precision": float(
            average_precision_score(
                y_test,
                probabilities
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        ),

        "Accuracy": float(
            accuracy_score(
                y_test,
                predictions
            )
        ),

        "Precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "F1_Score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "Decision_Threshold": float(threshold),

        "Batch_Inference_Time_Seconds": float(
            inference_time
        ),

        "Batch_Throughput_Records_Per_Second": float(
            len(y_test) / inference_time
            if inference_time > 0 else 0
        )
    }

    for name, value in metrics.items():
        print(f"{name:<40}: {value}")

    return metrics


# =========================================================
# 6. CONFUSION MATRIX
# =========================================================

def generate_confusion_matrix(y_test, predictions):
    """
    Generate and save the final confusion matrix.
    """

    print("\n========== CONFUSION MATRIX ==========")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"True Negatives  : {tn:,}")
    print(f"False Positives : {fp:,}")
    print(f"False Negatives : {fn:,}")
    print(f"True Positives  : {tp:,}")

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues"
    )

    ax.set_title("Credit Card Fraud Detection - Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Genuine", "Fraud"])
    ax.set_yticklabels(["Genuine", "Fraud"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="black",
                fontsize=12
            )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        EVALUATION_DIR / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Confusion matrix saved.")

    return {
        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp)
    }


# =========================================================
# 7. PRECISION-RECALL CURVE
# =========================================================

def generate_precision_recall_curve(y_test, probabilities):
    """
    Generate and save the precision-recall curve.

    Particularly important for extreme class imbalance.
    """

    precision, recall, thresholds = precision_recall_curve(
        y_test,
        probabilities
    )

    ap_score = average_precision_score(
        y_test,
        probabilities
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        recall,
        precision,
        label=f"XGBoost (AP = {ap_score:.4f})",
        linewidth=2
    )

    ax.axhline(
        y_test.mean(),
        linestyle="--",
        label="Random baseline"
    )

    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        EVALUATION_DIR / "precision_recall_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Precision-recall curve saved.")


# =========================================================
# 8. ROC CURVE
# =========================================================

def generate_roc_curve(y_test, probabilities):
    """
    Generate and save the ROC curve.
    """

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    auc_score = roc_auc_score(
        y_test,
        probabilities
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"XGBoost (AUC = {auc_score:.4f})",
        linewidth=2
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        EVALUATION_DIR / "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("ROC curve saved.")


# =========================================================
# 9. CLASSIFICATION REPORT
# =========================================================

def generate_classification_report(y_test, predictions):
    """
    Generate a detailed class-wise classification report.
    """

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Genuine", "Fraud"],
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========")
    print(report)

    report_path = (
        EVALUATION_DIR / "classification_report.txt"
    )

    with open(report_path, "w") as file:
        file.write(report)

    print("Classification report saved.")


# =========================================================
# 10. SAVE PREDICTION OUTPUTS
# =========================================================

def save_predictions(
    test_indices,
    y_test,
    probabilities,
    predictions
):
    """
    Save individual test transaction predictions.

    Original cleaned-dataset row positions are retained
    for traceability.
    """

    prediction_df = pd.DataFrame({

        "Original_Row_Index": test_indices,

        "Actual_Class": y_test.to_numpy(),

        "Fraud_Probability": probabilities,

        "Predicted_Class": predictions

    })

    prediction_path = (
        EVALUATION_DIR / "test_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print(f"\nPredictions saved: {prediction_path}")


# =========================================================
# 11. SAVE FINAL EVALUATION METRICS
# =========================================================

def save_evaluation_results(metrics, confusion_results):
    """
    Persist final test metrics and confusion matrix counts.
    """

    results = {
        **metrics,
        **confusion_results
    }

    metrics_path = (
        EVALUATION_DIR / "test_metrics.json"
    )

    with open(metrics_path, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print(f"\nMetrics saved: {metrics_path}")


# =========================================================
# 12. MAIN EXECUTION
# =========================================================

def main():

    # Step 1: Load serialized model and threshold
    model, threshold, metadata = load_model()

    # Step 2: Load untouched test partition
    X_test, y_test, test_indices = load_test_data()

    # Step 3: Generate predictions
    probabilities, predictions, inference_time = (
        generate_predictions(
            model,
            threshold,
            X_test
        )
    )

    # Step 4: Calculate final metrics
    metrics = calculate_metrics(
        y_test,
        probabilities,
        predictions,
        threshold,
        inference_time,
        metadata["selected_model"]
    )

    # Step 5: Generate confusion matrix
    confusion_results = generate_confusion_matrix(
        y_test,
        predictions
    )

    # Step 6: Generate evaluation curves
    generate_precision_recall_curve(
        y_test,
        probabilities
    )

    generate_roc_curve(
        y_test,
        probabilities
    )

    # Step 7: Generate classification report
    generate_classification_report(
        y_test,
        predictions
    )

    # Step 8: Save individual predictions
    save_predictions(
        test_indices,
        y_test,
        probabilities,
        predictions
    )

    # Step 9: Save final metrics
    save_evaluation_results(
        metrics,
        confusion_results
    )

    print("\n========== FINAL EVALUATION SUMMARY ==========")

    print("Serialized model loaded       : SUCCESS")
    print("Untouched test data loaded    : SUCCESS")
    print("Predictions generated         : SUCCESS")
    print("Test metrics calculated       : SUCCESS")
    print("Confusion matrix generated    : SUCCESS")
    print("PR curve generated            : SUCCESS")
    print("ROC curve generated           : SUCCESS")
    print("Classification report saved  : SUCCESS")
    print("Evaluation artifacts saved    : SUCCESS")

    print("\nFinal test evaluation completed.")


if __name__ == "__main__":
    main()
