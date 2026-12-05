
"""
Phase 1: Data Pipeline
-------------
Loads, validates and partitions the Credit Card Fraud Detection dataset.

Responsibilities:
1. Dataset ingestion and structural validation.
2. Missing-value and duplicate checks.
3. Target class distribution analysis.
4. Stratified train/validation/test splitting (70:15:15).

Leakage safeguard:
No preprocessing transformations are fitted in this module.
They will be fitted exclusively on the training data during model training.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np


# ---------------------------------------------------------
# 1. Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

TARGET = "Class"

RANDOM_STATE = 42


# ---------------------------------------------------------
# 2. Dataset ingestion
# ---------------------------------------------------------

def load_data(file_path=DATA_PATH):
    """Load the raw transaction dataset."""

    if not Path(file_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("\n========== DATA INGESTION ==========")
    print(f"Dataset loaded successfully: {df.shape}")
    print(f"Number of transactions: {len(df):,}")

    return df


# ---------------------------------------------------------
# 3. Data validation
# ---------------------------------------------------------

def validate_data(df):
    """Validate dataset structure, target and data quality."""

    print("\n========== DATA VALIDATION ==========")

    # Expected features in the Kaggle dataset
    expected_columns = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount", TARGET]
    )

    missing_columns = set(expected_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    if not set(df[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("Target must contain only binary labels 0 and 1.")

    if df[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")

    non_numeric = df.select_dtypes(exclude="number").columns.tolist()

    if non_numeric:
        raise ValueError(
            f"Non-numeric columns detected: {non_numeric}"
        )

    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    print(f"Missing values: {missing_values:,}")
    print(f"Exact duplicate rows: {duplicate_rows:,}")

    print("\nDataset validation passed.")

    return {
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows
    }



# ---------------------------------------------------------
# 4. Duplicate analysis and removal
# ---------------------------------------------------------

def analyze_and_remove_duplicates(df):
    """
    Investigate and remove exact duplicate records.

    Also checks whether identical feature vectors have
    conflicting target labels.

    Only exact full-row duplicates are removed.
    Records with identical features but different labels
    are retained for further investigation.
    """

    print("\n========== DUPLICATE ANALYSIS ==========")

    # Count repeated complete rows (including target)
    exact_duplicate_mask = df.duplicated(keep="first")
    exact_duplicate_count = int(exact_duplicate_mask.sum())

    print(f"Exact duplicate occurrences: {exact_duplicate_count:,}")

    # Check identical features with potentially different labels
    feature_columns = df.columns.drop(TARGET)

    feature_duplicate_mask = df.duplicated(
        subset=feature_columns,
        keep=False
    )

    feature_duplicates = df.loc[
        feature_duplicate_mask,
        list(feature_columns) + [TARGET]
    ]

    if not feature_duplicates.empty:

        label_counts = feature_duplicates.groupby(
            list(feature_columns),
            dropna=False
        )[TARGET].nunique()

        conflicting_groups = int((label_counts > 1).sum())

    else:
        conflicting_groups = 0

    print(
        "Identical feature groups with conflicting labels: "
        f"{conflicting_groups:,}"
    )

    # Remove only exact full-row duplicates
    cleaned_df = (
    df.drop_duplicates(keep="first")
      .reset_index(drop=True)
      .copy()
                )
    
    removed_count = len(df) - len(cleaned_df)

    print(f"Rows removed: {removed_count:,}")
    print(f"Records before cleaning: {len(df):,}")
    print(f"Records after cleaning : {len(cleaned_df):,}")

    print("\nDuplicate removal completed.")

    return cleaned_df



# ---------------------------------------------------------
# 4. Class imbalance analysis
# ---------------------------------------------------------

def analyze_class_distribution(df):
    """Display genuine vs fraudulent transaction distribution."""

    print("\n========== CLASS DISTRIBUTION ==========")

    counts = df[TARGET].value_counts().sort_index()
    percentages = df[TARGET].value_counts(normalize=True).sort_index() * 100

    distribution = pd.DataFrame({
        "Transaction_Count": counts,
        "Percentage": percentages
    })

    distribution.index = ["Genuine", "Fraud"]

    print(distribution)

    fraud_ratio = counts.loc[1] / len(df) * 100

    print(f"\nFraud prevalence: {fraud_ratio:.4f}%")

    return distribution


# ---------------------------------------------------------
# 5. Stratified train-validation-test split
# ---------------------------------------------------------

def split_data(df):
    """
    Split dataset into:
    Training   : 70%
    Validation : 15%
    Testing    : 15%

    Stratification preserves the fraud-to-genuine ratio
    across all three partitions.
    """

    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    # First split: 70% training, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # Second split: 15% validation, 15% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    print("\n========== DATA PARTITIONING ==========")

    partitions = {
        "Training": (X_train, y_train),
        "Validation": (X_val, y_val),
        "Testing": (X_test, y_test)
    }

    for name, (X_part, y_part) in partitions.items():

        fraud_count = int(y_part.sum())
        total = len(y_part)

        print(f"\n{name} Set")
        print(f"Total records : {total:,}")
        print(f"Fraud records : {fraud_count:,}")
        print(f"Fraud ratio   : {fraud_count / total * 100:.4f}%")

    return {
    "X_train": X_train,
    "X_val": X_val,
    "X_test": X_test,
    "y_train": y_train,
    "y_val": y_val,
    "y_test": y_test,

    # Save original row positions in the cleaned dataset
    "train_indices": X_train.index.to_numpy(),
    "validation_indices": X_val.index.to_numpy(),
    "test_indices": X_test.index.to_numpy()
 }


# ---------------------------------------------------------
# 6. Persist cleaned data and partition indices
# ---------------------------------------------------------

def save_processed_data(df, datasets):
    """
    Save the cleaned dataset and reproducible split indices.

    The indices correspond to row positions in the cleaned
    dataset, allowing downstream scripts to recreate the
    exact same train-validation-test partitions.
    """

    processed_dir = PROJECT_ROOT / "data" / "processed"

    # Create directory if it does not exist
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Save cleaned dataset
    cleaned_path = processed_dir / "cleaned_transactions.csv"

    df.to_csv(cleaned_path, index=False)

    # Save partition indices
    index_files = {
        "train_indices": "train_indices.npy",
        "validation_indices": "validation_indices.npy",
        "test_indices": "test_indices.npy"
    }

    for key, filename in index_files.items():

        file_path = processed_dir / filename

        np.save(file_path, datasets[key])

        print(f"Saved: {file_path.name}")

    print(f"\nCleaned dataset saved: {cleaned_path}")
    print("All processed data artifacts saved successfully.")


# ---------------------------------------------------------
# 7. Main execution
# ---------------------------------------------------------

def main():

    # Step 1: Load original dataset
    df = load_data()

    # Step 2: Validate original dataset
    validate_data(df)

    # Step 3: Remove exact duplicates
    df = analyze_and_remove_duplicates(df)

    # Step 4: Analyze cleaned class distribution
    analyze_class_distribution(df)

    # Step 5: Create stratified partitions
    datasets = split_data(df)

    # Step 6: Persist cleaned data and split indices
    save_processed_data(df, datasets)

    print("\n========== PIPELINE SUMMARY ==========")
    print("Data ingestion       : SUCCESS")
    print("Data validation      : SUCCESS")
    print("Duplicate handling   : SUCCESS")
    print("Class analysis       : SUCCESS")
    print("Stratified splitting : SUCCESS")
    print("Artifact persistence : SUCCESS")

    return datasets


if __name__ == "__main__":
    main()

