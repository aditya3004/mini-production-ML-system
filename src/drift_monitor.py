"""
======================
Data Drift Monitoring

A model trained on historical data may become less reliable when 
real-world transaction patterns change. 
We will build a monitoring system to detect such changes.

We'll implement:
1. Population Stability Index (PSI): Measures changes in feature distributions between 
training/reference data and new incoming data.
2. Kolmogorov–Smirnov (KS) test: Tests whether two numerical distributions differ statistically.
3. Feature-level drift report: Identifies which features have changed.
4. Monitoring output: Saves results in a CSV file for analysis.

We'll use the original training partition as the reference distribution 
and simulate incoming production data using the held-out test partition. 
This is a controlled simulation, not evidence of actual live production drift.
"""

"""
Feature-level data drift monitoring using PSI and KS tests.

Reference dataset: Training partition
Current dataset: Held-out test partition (production-data simulation)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_transactions.csv"
TRAIN_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "train_indices.npy"
TEST_INDEX_PATH = PROJECT_ROOT / "data" / "processed" / "test_indices.npy"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "drift_monitoring"

PSI_THRESHOLD = 0.20
KS_PVALUE_THRESHOLD = 0.05
NUMBER_OF_BINS = 10


# ---------------------------------------------------------
# Population Stability Index
# ---------------------------------------------------------

def calculate_psi(reference, current, bins=NUMBER_OF_BINS):
    """Calculate PSI using reference-distribution quantile bins."""

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    # Derive bin boundaries from the reference distribution.
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    # Handle constant or nearly constant features.
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    # Apply small smoothing to avoid division by zero.
    reference_pct = (reference_counts + 1e-6) / (
        reference_counts.sum() + 1e-6 * len(reference_counts)
    )

    current_pct = (current_counts + 1e-6) / (
        current_counts.sum() + 1e-6 * len(current_counts)
    )

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


# ---------------------------------------------------------
# Feature-level drift analysis
# ---------------------------------------------------------

def monitor_drift(reference_df, current_df):

    feature_columns = [
        col for col in reference_df.columns if col != "Class"
    ]

    results = []

    for feature in feature_columns:

        reference = reference_df[feature].dropna().values
        current = current_df[feature].dropna().values

        psi = calculate_psi(reference, current)

        ks_result = ks_2samp(reference, current)

        results.append({
            "Feature": feature,
            "PSI": psi,
            "KS_Statistic": float(ks_result.statistic),
            "KS_P_Value": float(ks_result.pvalue),
            "PSI_Drift": bool(psi >= PSI_THRESHOLD),
            "KS_Drift": bool(ks_result.pvalue < KS_PVALUE_THRESHOLD),
        })

    report = pd.DataFrame(results)

    report = report.sort_values(
        by="PSI",
        ascending=False
    ).reset_index(drop=True)

    return report


# ---------------------------------------------------------
# Main execution
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned transaction dataset...")

    data = pd.read_csv(DATA_PATH)

    train_indices = np.load(TRAIN_INDEX_PATH)
    test_indices = np.load(TEST_INDEX_PATH)

    reference_df = data.iloc[train_indices].copy()
    current_df = data.iloc[test_indices].copy()

    print(f"Reference records: {len(reference_df):,}")
    print(f"Current records:   {len(current_df):,}")

    print("\nRunning feature-level drift analysis...")

    report = monitor_drift(reference_df, current_df)

    report_path = OUTPUT_DIR / "drift_report.csv"
    report.to_csv(report_path, index=False)

    drifted_features = int(report["PSI_Drift"].sum())

    summary = {
        "reference_records": len(reference_df),
        "current_records": len(current_df),
        "features_monitored": len(report),
        "psi_threshold": PSI_THRESHOLD,
        "ks_pvalue_threshold": KS_PVALUE_THRESHOLD,
        "psi_drifted_features": drifted_features,
        "ks_drifted_features": int(report["KS_Drift"].sum()),
        "monitoring_status": (
            "DRIFT_DETECTED"
            if drifted_features > 0
            else "NO_SIGNIFICANT_PSI_DRIFT"
        ),
    }

    summary_path = OUTPUT_DIR / "drift_summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\n========== DRIFT MONITORING SUMMARY ==========")
    print(json.dumps(summary, indent=4))

    print("\nTop 10 features by PSI:")
    print(report.head(10).to_string(index=False))

    print(f"\nReport saved: {report_path}")
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()
