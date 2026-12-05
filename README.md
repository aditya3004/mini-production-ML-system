# Mini Production ML System: Financial Transaction Fraud Detection

**Course:** ML Model Engineering — BITS Pilani WILP  
**Assignment:** Design & Build a Mini Production ML System  
**Author:** Aditya Kumar  
**Dataset:** [Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Repository:** `ADD_PUBLIC_GITHUB_OR_GITLAB_URL`

## 1. Project overview

This project implements an end-to-end machine-learning system to identify potentially fraudulent credit-card transactions. It covers data ingestion and leakage-aware partitioning, imbalanced classification, model selection and evaluation, serialized inference artifacts, a FastAPI prediction service, empirical API benchmarking, automated robustness tests, and feature-drift monitoring.

The dataset contains 284,807 transactions with 30 input features (`Time`, `V1`–`V28`, and `Amount`) and a binary target (`Class`: 1 = fraud, 0 = genuine). Exact duplicate rows were removed before partitioning.

## 2. Repository structure

```text
mini-production-ML-system/
├── artifacts/
│   ├── fraud_detection_pipeline.joblib
│   ├── model_metadata.json
│   ├── validation_results.csv
│   ├── api_benchmark_results.csv
│   ├── evaluation/
│   │   ├── test_metrics.json
│   │   ├── classification_report.txt
│   │   ├── confusion_matrix.png
│   │   ├── precision_recall_curve.png
│   │   ├── roc_curve.png
│   │   └── test_predictions.csv
│   └── drift_monitoring/
│       ├── drift_report.csv
│       └── drift_summary.json
├── data/
│   ├── creditcard.csv
│   └── processed/
│       ├── cleaned_transactions.csv
│       ├── train_indices.npy
│       ├── validation_indices.npy
│       └── test_indices.npy
├── serving/
│   ├── __init__.py
│   ├── app.py
│   ├── schemas.py
│   ├── benchmark.py
│   └── test_api.py
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── drift_monitor.py
├── tests/
│   ├── test_api_endpoints.py
│   └── test_validation.py
├── requirements.txt
└── README.md
```

## 3. Environment setup

Python 3.14.3 was used during development on Windows. Create and activate a virtual environment:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the Kaggle dataset at `data/creditcard.csv`. The expected CSV filename is `creditcard.csv`.

> **Dependency note:** The development environment required `httpx2` for the installed Starlette `TestClient` integration. It is included in `requirements.txt` if retained in the project environment. Reproduce the environment with the committed dependency pins.

## 4. Reproducible execution

Run commands from the project root.

### 4.1 Data preparation and split

```powershell
python src/data_pipeline.py
```

This validates the source data, removes exact duplicate rows, and creates the cleaned dataset and fixed train/validation/test row-index files.

### 4.2 Train and select a model

```powershell
python src/train.py
```

The training script compares a prior-probability dummy baseline, class-weighted logistic regression, and XGBoost. Model selection and threshold selection use the validation partition. The selected pipeline and metadata are saved under `artifacts/`.

### 4.3 Evaluate the frozen model

```powershell
python src/evaluate.py
```

Evaluation uses the held-out test partition. It writes test metrics, a classification report, confusion matrix, precision-recall and ROC curves, and row-level predictions under `artifacts/evaluation/`.

### 4.4 Start the REST API

```powershell
python -m uvicorn serving.app:app --host 127.0.0.1 --port 8000
```

Interactive API documentation: `http://127.0.0.1:8000/docs`

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Prediction endpoint: `POST http://127.0.0.1:8000/predict`

Example request structure (supply all 30 numerical features):

```json
{
  "features": {
    "Time": 0.0,
    "V1": 0.0,
    "V2": 0.0,
    "V3": 0.0,
    "V4": 0.0,
    "V5": 0.0,
    "V6": 0.0,
    "V7": 0.0,
    "V8": 0.0,
    "V9": 0.0,
    "V10": 0.0,
    "V11": 0.0,
    "V12": 0.0,
    "V13": 0.0,
    "V14": 0.0,
    "V15": 0.0,
    "V16": 0.0,
    "V17": 0.0,
    "V18": 0.0,
    "V19": 0.0,
    "V20": 0.0,
    "V21": 0.0,
    "V22": 0.0,
    "V23": 0.0,
    "V24": 0.0,
    "V25": 0.0,
    "V26": 0.0,
    "V27": 0.0,
    "V28": 0.0,
    "Amount": 0.0
  }
}
```

The example values above illustrate the request schema only; they are not a representative transaction. The API validates the feature schema and returns the predicted class, fraud probability, model name, and decision threshold.

### 4.5 API benchmark

With the API running in one terminal, execute the benchmark from a second terminal:

```powershell
python serving/benchmark.py
```

The benchmark records sequential and concurrent request latency, percentiles, throughput, and errors in `artifacts/api_benchmark_results.csv`.

### 4.6 Automated tests

From the project root:

```powershell
python -m pytest -v
```

The completed suite contains nine tests across API health/prediction and input validation/robustness.

### 4.7 Drift monitoring

```powershell
python src/drift_monitor.py
```

The script compares the training partition with the held-out test partition as a simulated incoming-data sample. It writes `drift_report.csv` and `drift_summary.json` under `artifacts/drift_monitoring/`.

## 5. Key results

### Dataset and split

- Original records: 284,807
- Exact duplicate occurrences removed: 1,081
- Cleaned records: 283,726
- Genuine records: 283,253
- Fraud records: 473
- Stratified split: 70% train / 15% validation / 15% test
- Train: 198,608 records (331 fraud)
- Validation: 42,559 records (71 fraud)
- Test: 42,559 records (71 fraud)

### Validation model selection

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Prior dummy | 0.001668 | 0.500000 | 0.0000 | 0.0000 | 0.0000 | 0.500 |
| Class-weighted Logistic Regression | 0.697147 | 0.971872 | 0.7403 | 0.8028 | 0.7703 | 0.999 |
| XGBoost | 0.836459 | 0.973830 | 1.0000 | 0.7465 | 0.8548 | 0.967 |

XGBoost was selected using validation Average Precision. The operating threshold of 0.967 was selected on the validation partition.

### Held-out test evaluation

| Metric | Result |
|---|---:|
| Average Precision | 0.790673 |
| ROC-AUC | 0.965294 |
| Accuracy | 0.999460 |
| Precision | 0.900000 |
| Recall | 0.760563 |
| F1-score | 0.824427 |
| True positives | 54 |
| False positives | 6 |
| False negatives | 17 |
| True negatives | 42,482 |

Accuracy is reported for completeness but is not the primary selection metric because fraud represents only about 0.167% of the cleaned dataset. Average Precision, precision, recall, and F1 provide more useful information about minority-class performance.

### API benchmark

| Mode | Requests | Mean latency | p50 | p95 | p99 | Throughput | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequential, 1 worker | 200 | 24.424 ms | 21.680 ms | 37.684 ms | 56.149 ms | 40.52 RPS | 0 |
| Concurrent, 10 workers | 200 | 191.333 ms | 190.455 ms | 230.791 ms | 264.201 ms | 51.62 RPS | 0 |

The local concurrent benchmark increased throughput by approximately 27.4% compared with sequential execution, while increasing per-request latency. These results are specific to the development machine and benchmark configuration.

### Drift monitoring

- Features monitored: 30
- PSI threshold: 0.20
- Features crossing PSI threshold: 0
- KS-significant features: 1 (V16; p = 0.001302)
- PSI for V16: 0.000416

The KS result is statistically significant, but the very low PSI indicates a negligible shift magnitude under the selected PSI binning approach. The held-out test set is a simulation, not live production traffic.

## 6. Operational considerations and limitations

- The API validates the presence and numeric form of the 30 expected features and rejects malformed payloads with HTTP validation errors.
- The model is loaded at application startup and reused for subsequent inference requests.
- The service returns an explicit error rather than silently treating a model-scoring failure as a genuine transaction; confirm the exact exception-handling behaviour in `serving/app.py` before making a stronger reliability claim.
- The robustness suite contains nine automated tests. Extreme finite values are checked for service stability, not for statistical plausibility.
- PSI and KS monitoring are implemented as an offline comparison script. A production deployment should schedule monitoring against a rolling reference/current window and alert on configured thresholds.
- The benchmark is a local experiment, not a production capacity guarantee.
- Dedicated live system-resource monitoring and an independently tested model-scoring fallback have not been implemented in this version.
- Model performance should be monitored after deployment, especially recall and false-negative behaviour. A fraud score is a decision-support signal and should be integrated with appropriate review or transaction-control policies.

## 7. Code repository

**Public repository:** `ADD_PUBLIC_GITHUB_OR_GITLAB_URL`

The public repository URL must be inserted here and on the title page of the final PDF before submission. Ensure that the repository contains source code, pinned dependencies, reproducible commands, and the required non-sensitive artifacts. Do not publish credentials or restricted/private transaction data.

## 8. License and dataset

Dataset source: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Review the dataset's terms and attribution requirements before redistribution.
