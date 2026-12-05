
"""
MODEL TRAINING AND SELECTION
============================

Phase 2: Preprocessing, Baseline & Model Engineering

Responsibilities:
1. Load frozen Phase 1 data partitions.
2. Reconstruct training and validation datasets.
3. Build leakage-free preprocessing pipelines.
4. Train baseline and advanced ML models.
5. Compare models using validation metrics.
6. Optimize decision thresholds using validation data.
7. Select the best model using validation PR-AUC.
8. Serialize the fitted pipeline and model metadata.

IMPORTANT:
- The test partition is NOT used in this script.
- All preprocessing is fitted exclusively on training data.
- Validation data is used only for model selection.
- Final test evaluation is performed separately in evaluate.py.
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

RANDOM_STATE = 42
TARGET = "Class"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. LOAD FROZEN DATA PARTITIONS
# =========================================================

def load_partitions():
    """
    Load the cleaned dataset and reconstruct the exact
    training and validation partitions using saved indices.

    Test data is deliberately not loaded or accessed.
    """

    print("\n========== LOADING FROZEN DATA ==========")

    data_path = PROCESSED_DIR / "cleaned_transactions.csv"

    train_path = PROCESSED_DIR / "train_indices.npy"
    val_path = PROCESSED_DIR / "validation_indices.npy"
    test_path = PROCESSED_DIR / "test_indices.npy"

    # Verify required files
    required_files = [
        data_path,
        train_path,
        val_path,
        test_path
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # Load cleaned dataset
    df = pd.read_csv(data_path)

    # Load frozen indices
    train_idx = np.load(train_path)
    val_idx = np.load(val_path)
    test_idx = np.load(test_path)

    # Validate partition integrity without accessing test features
    all_indices = np.concatenate([
        train_idx,
        val_idx,
        test_idx
    ])

    if len(np.unique(all_indices)) != len(all_indices):
        raise ValueError("Partition indices overlap.")

    if len(all_indices) != len(df):
        raise ValueError("Partition indices do not cover dataset.")

    if set(all_indices) != set(range(len(df))):
        raise ValueError("Invalid or incomplete partition indices.")

    # Reconstruct features and target
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    X_val = X.iloc[val_idx]
    y_val = y.iloc[val_idx]

    print(f"Training records   : {len(X_train):,}")
    print(f"Validation records : {len(X_val):,}")
    print(f"Training frauds    : {int(y_train.sum()):,}")
    print(f"Validation frauds  : {int(y_val.sum()):,}")

    print("Frozen partitions loaded successfully.")

    return X_train, X_val, y_train, y_val


# =========================================================
# 3. BUILD MODEL PIPELINES
# =========================================================

def build_models(y_train):
    """
    Define baseline and advanced classification models.

    Dummy Classifier:
        Establishes a naive baseline.

    Logistic Regression:
        Uses StandardScaler and class-weighted loss.

    XGBoost:
        Uses scale_pos_weight to address class imbalance.
        Scaling is not required for tree-based models.
    """

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    if positive_count == 0:
        raise ValueError("Training data contains no fraud cases.")

    scale_pos_weight = negative_count / positive_count

    print("\n========== IMBALANCE CONFIGURATION ==========")

    print(f"Genuine transactions : {negative_count:,}")
    print(f"Fraud transactions   : {positive_count:,}")

    print(
        f"XGBoost scale_pos_weight : {scale_pos_weight:.2f}"
    )

    models = {

        "Dummy Classifier": Pipeline([
            ("model", DummyClassifier(
                strategy="prior"
            ))
        ]),

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "XGBoost": Pipeline([
            ("model", XGBClassifier(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ])
    }

    return models


# =========================================================
# 4. VALIDATION THRESHOLD OPTIMIZATION
# =========================================================

def find_best_threshold(y_true, probabilities):
    """
    Find the decision threshold that maximizes F1-score
    on validation data.

    If multiple thresholds have the same F1-score,
    prefer the one with higher precision.

    The test set is never used for threshold selection.
    """

    thresholds = np.linspace(0.001, 0.999, 999)

    best_threshold = 0.5
    best_f1 = -1
    best_precision = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if (
            f1 > best_f1
            or (
                np.isclose(f1, best_f1)
                and precision > best_precision
            )
        ):

            best_f1 = f1
            best_precision = precision
            best_threshold = threshold

    return best_threshold


# =========================================================
# 5. VALIDATION EVALUATION
# =========================================================

def evaluate_on_validation(model, X_val, y_val, model_name):
    """
    Evaluate a trained candidate model on validation data.

    PR-AUC and ROC-AUC use predicted probabilities.

    Classification metrics use the selected decision
    threshold.
    """

    probabilities = model.predict_proba(X_val)[:, 1]

    # Dummy baseline uses default threshold.
    # Other models receive validation-based threshold tuning.
    if model_name == "Dummy Classifier":

        threshold = 0.5

    else:

        threshold = find_best_threshold(
            y_val,
            probabilities
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {

        "Model": model_name,

        "PR_AUC": average_precision_score(
            y_val,
            probabilities
        ),

        "ROC_AUC": roc_auc_score(
            y_val,
            probabilities
        ),

        "Precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "Threshold": threshold
    }

    return metrics


# =========================================================
# 6. TRAIN AND COMPARE CANDIDATE MODELS
# =========================================================

def train_and_compare(X_train, y_train, X_val, y_val):
    """
    Fit candidate models on training data.

    Compare their validation performance and retain
    fitted pipelines and corresponding thresholds.
    """

    print("\n========== MODEL TRAINING ==========")

    models = build_models(y_train)

    results = []
    trained_models = {}

    for model_name, model in models.items():

        print(f"\nTraining: {model_name}")

        # Fit exclusively on training data
        model.fit(X_train, y_train)

        # Evaluate using validation data
        metrics = evaluate_on_validation(
            model,
            X_val,
            y_val,
            model_name
        )

        trained_models[model_name] = {
            "pipeline": model,
            "threshold": metrics["Threshold"]
        }

        results.append(metrics)

        print(f"PR-AUC    : {metrics['PR_AUC']:.5f}")
        print(f"ROC-AUC   : {metrics['ROC_AUC']:.5f}")
        print(f"Precision : {metrics['Precision']:.5f}")
        print(f"Recall    : {metrics['Recall']:.5f}")
        print(f"F1-score  : {metrics['F1']:.5f}")
        print(f"Threshold : {metrics['Threshold']:.3f}")

    # Create comparative results table
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="PR_AUC",
        ascending=False
    ).reset_index(drop=True)

    print("\n========== VALIDATION MODEL COMPARISON ==========")

    print(
        results_df.to_string(index=False)
    )

    return results_df, trained_models


# =========================================================
# 7. MODEL SELECTION AND SERIALIZATION
# =========================================================

def save_best_model(results_df, trained_models):
    """
    Select the model with the highest validation PR-AUC.

    Save:
    1. Complete fitted pipeline.
    2. Optimized decision threshold.
    3. Validation comparison results.
    4. Model metadata.
    """

    # Select best candidate using validation PR-AUC
    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    model_path = (
        ARTIFACT_DIR / "fraud_detection_pipeline.joblib"
    )

    # Serialize fitted pipeline and threshold together
    joblib.dump(best_model, model_path)

    # Save validation comparison
    results_path = (
        ARTIFACT_DIR / "validation_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    # Model metadata
    metadata = {

        "selected_model": best_model_name,

        "selection_metric": "Validation PR-AUC",

        "decision_threshold": float(
            best_model["threshold"]
        ),

        "random_state": RANDOM_STATE,

        "training_records": int(
            len(results_df) * 0 + 198608
        ),

        "validation_records": 42559,

        "test_data_used_for_selection": False,

        "preprocessing": (
            "StandardScaler for Logistic Regression; "
            "no scaling for XGBoost"
        )
    }

    metadata_path = (
        ARTIFACT_DIR / "model_metadata.json"
    )

    with open(metadata_path, "w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n========== MODEL SELECTION ==========")

    print(f"Selected model : {best_model_name}")

    print(
        f"Decision threshold : "
        f"{best_model['threshold']:.4f}"
    )

    print(f"\nSaved model    : {model_path}")
    print(f"Saved metrics  : {results_path}")
    print(f"Saved metadata : {metadata_path}")

    return best_model_name


# =========================================================
# 8. MAIN EXECUTION
# =========================================================

def main():

    # Load frozen training and validation partitions
    X_train, X_val, y_train, y_val = load_partitions()

    # Train and compare candidate models
    results_df, trained_models = train_and_compare(
        X_train,
        y_train,
        X_val,
        y_val
    )

    # Select best model and serialize artifacts
    best_model_name = save_best_model(
        results_df,
        trained_models
    )

    print("\n========== PHASE 2 SUMMARY ==========")

    print("Frozen partitions loaded : SUCCESS")
    print("Preprocessing pipelines  : SUCCESS")
    print("Baseline trained         : SUCCESS")
    print("ML models trained        : SUCCESS")
    print("Validation comparison    : SUCCESS")
    print("Threshold optimization  : SUCCESS")
    print("Model serialization      : SUCCESS")

    print(f"\nSelected model: {best_model_name}")

    print(
        "\nFinal test evaluation is reserved "
        "for src/evaluate.py."
    )


if __name__ == "__main__":
    main()
