
"""
EMPIRICAL API PERFORMANCE BENCHMARKING
=========================


Measures:
1. Sequential API latency.
2. Concurrent API latency.
3. p50, p95 and p99 latency.
4. Request throughput.
5. Successful request rate.
6. API error rate.

Uses actual held-out test transactions as request payloads.

We will perform two experiments:
1. Sequential benchmarking: 200 requests, one at a time.
2. Concurrent benchmarking: 200 requests, with 10 concurrent workers.
We will use both fraud and genuine transaction payloads from the frozen test dataset.

IMPORTANT:
This benchmark measures client-observed HTTP latency,
including network and serialization overhead.
It is not pure model inference time.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import pandas as pd
import requests


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EVALUATION_DIR = (
    PROJECT_ROOT / "artifacts" / "evaluation"
)

API_URL = "http://127.0.0.1:8000/predict"

NUM_REQUESTS = 200
NUM_WORKERS = 10
WARMUP_REQUESTS = 20

REQUEST_TIMEOUT = 10


# =========================================================
# 2. LOAD TEST PAYLOADS
# =========================================================

def load_test_payloads():
    """
    Load one correctly classified fraud and one correctly
    classified genuine transaction from the test dataset.
    """

    print("\n========== LOADING BENCHMARK DATA ==========")

    data_path = (
        PROCESSED_DIR / "cleaned_transactions.csv"
    )

    predictions_path = (
        EVALUATION_DIR / "test_predictions.csv"
    )

    df = pd.read_csv(data_path)

    predictions = pd.read_csv(predictions_path)

    # Select a correctly detected fraud transaction
    fraud_row = predictions[
        (predictions["Actual_Class"] == 1) &
        (predictions["Predicted_Class"] == 1)
    ].iloc[0]

    # Select a correctly classified genuine transaction
    genuine_row = predictions[
        (predictions["Actual_Class"] == 0) &
        (predictions["Predicted_Class"] == 0)
    ].iloc[0]

    fraud_sample = df.iloc[
        int(fraud_row["Original_Row_Index"])
    ]

    genuine_sample = df.iloc[
        int(genuine_row["Original_Row_Index"])
    ]

    fraud_payload = {
        "features": fraud_sample.drop("Class").to_dict()
    }

    genuine_payload = {
        "features": genuine_sample.drop("Class").to_dict()
    }

    print("Fraud payload loaded.")
    print("Genuine payload loaded.")

    return fraud_payload, genuine_payload


# =========================================================
# 3. SINGLE API REQUEST
# =========================================================

def send_request(payload):
    """
    Send one request and measure client-observed latency.

    Returns latency in milliseconds and request status.
    """

    start_time = time.perf_counter()

    try:

        response = requests.post(
            API_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        result = response.json()

        if result.get("status") != "success":
            raise ValueError("Unexpected API response.")

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        return latency, True

    except Exception as error:

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        return latency, False


# =========================================================
# 4. WARM-UP REQUESTS
# =========================================================

def warm_up_api(payloads):
    """
    Execute warm-up requests before collecting metrics.

    This reduces the influence of initial startup overhead.
    """

    print("\n========== API WARM-UP ==========")

    for i in range(WARMUP_REQUESTS):

        payload = payloads[i % len(payloads)]

        _, success = send_request(payload)

        if not success:
            raise RuntimeError(
                "API warm-up request failed."
            )

    print(f"Warm-up requests completed: {WARMUP_REQUESTS}")


# =========================================================
# 5. CALCULATE BENCHMARK METRICS
# =========================================================

def calculate_statistics(latencies, successes, elapsed):
    """
    Calculate latency percentiles, throughput and error rate.
    """

    total_requests = len(latencies)

    successful_requests = sum(successes)

    failed_requests = total_requests - successful_requests

    if successful_requests > 0:

        successful_latencies = np.array([
            latency
            for latency, success in zip(latencies, successes)
            if success
        ])

        p50 = np.percentile(successful_latencies, 50)
        p95 = np.percentile(successful_latencies, 95)
        p99 = np.percentile(successful_latencies, 99)
        mean_latency = np.mean(successful_latencies)

    else:

        p50 = p95 = p99 = mean_latency = float("nan")


    # Throughput = successful requests per second
    throughput = (
        successful_requests / elapsed
        if elapsed > 0 else 0
    )

    # Error rate = failed requests / total requests * 100
    error_rate = (
        failed_requests / total_requests * 100
        if total_requests > 0 else 0
    )

    return {
        "Total_Requests": total_requests,
        "Successful_Requests": successful_requests,
        "Failed_Requests": failed_requests,
        "Mean_Latency_ms": mean_latency,
        "P50_Latency_ms": p50,
        "P95_Latency_ms": p95,
        "P99_Latency_ms": p99,
        "Throughput_RPS": throughput,
        "Error_Rate_Percent": error_rate
    }


# =========================================================
# 6. SEQUENTIAL BENCHMARK
# =========================================================

def benchmark_sequential(payloads):
    """
    Execute requests one after another.

    Only one request is in flight at a time.
    """

    print("\n========== SEQUENTIAL BENCHMARK ==========")

    latencies = []
    successes = []

    start_time = time.perf_counter()

    for i in range(NUM_REQUESTS):

        payload = payloads[i % len(payloads)]

        latency, success = send_request(payload)

        latencies.append(latency)
        successes.append(success)

    elapsed = time.perf_counter() - start_time

    results = calculate_statistics(
        latencies,
        successes,
        elapsed
    )

    print(f"Total requests : {results['Total_Requests']}")
    print(f"Successful     : {results['Successful_Requests']}")
    print(f"Failed         : {results['Failed_Requests']}")
    print(f"Mean latency   : {results['Mean_Latency_ms']:.3f} ms")
    print(f"p50 latency    : {results['P50_Latency_ms']:.3f} ms")
    print(f"p95 latency    : {results['P95_Latency_ms']:.3f} ms")
    print(f"p99 latency    : {results['P99_Latency_ms']:.3f} ms")
    print(f"Throughput     : {results['Throughput_RPS']:.2f} RPS")
    print(f"Error rate     : {results['Error_Rate_Percent']:.2f}%")

    return results


# =========================================================
# 7. CONCURRENT BENCHMARK
# =========================================================

def benchmark_concurrent(payloads):
    """
    Execute multiple simultaneous API requests.

    ThreadPoolExecutor simulates concurrent API clients.
    """

    print("\n========== CONCURRENT BENCHMARK ==========")

    latencies = []
    successes = []

    start_time = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=NUM_WORKERS
    ) as executor:

        futures = [
            executor.submit(
                send_request,
                payloads[i % len(payloads)]
            )
            for i in range(NUM_REQUESTS)
        ]

        for future in futures:

            latency, success = future.result()

            latencies.append(latency)
            successes.append(success)

    elapsed = time.perf_counter() - start_time

    results = calculate_statistics(
        latencies,
        successes,
        elapsed
    )

    print(f"Concurrent workers : {NUM_WORKERS}")
    print(f"Total requests     : {results['Total_Requests']}")
    print(f"Successful         : {results['Successful_Requests']}")
    print(f"Failed             : {results['Failed_Requests']}")
    print(f"Mean latency       : {results['Mean_Latency_ms']:.3f} ms")
    print(f"p50 latency        : {results['P50_Latency_ms']:.3f} ms")
    print(f"p95 latency        : {results['P95_Latency_ms']:.3f} ms")
    print(f"p99 latency        : {results['P99_Latency_ms']:.3f} ms")
    print(f"Throughput         : {results['Throughput_RPS']:.2f} RPS")
    print(f"Error rate         : {results['Error_Rate_Percent']:.2f}%")

    return results


# =========================================================
# 8. SAVE BENCHMARK RESULTS
# =========================================================

def save_results(sequential_results, concurrent_results):
    """
    Save benchmark results in CSV format.
    """

    results_df = pd.DataFrame([
        {
            "Experiment": "Sequential",
            **sequential_results
        },
        {
            "Experiment": "Concurrent",
            **concurrent_results
        }
    ])

    output_path = (
        PROJECT_ROOT / "artifacts"
        / "api_benchmark_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nBenchmark results saved: {output_path}")


# =========================================================
# 9. MAIN EXECUTION
# =========================================================

def main():

    print("\n==========================================")
    print(" FRAUD DETECTION API PERFORMANCE BENCHMARK")
    print("==========================================")

    # Load genuine and fraudulent transaction payloads
    fraud_payload, genuine_payload = load_test_payloads()

    payloads = [
        fraud_payload,
        genuine_payload
    ]

    # Verify API availability
    try:

        response = requests.get(
            "http://127.0.0.1:8000/health",
            timeout=5
        )

        response.raise_for_status()

        print("\nAPI health check: SUCCESS")

    except requests.RequestException as error:

        raise RuntimeError(
            f"API is unavailable: {error}"
        )

    # Warm-up
    warm_up_api(payloads)

    # Sequential experiment
    sequential_results = benchmark_sequential(payloads)

    # Concurrent experiment
    concurrent_results = benchmark_concurrent(payloads)

    # Persist results
    save_results(
        sequential_results,
        concurrent_results
    )

    print("\n========== BENCHMARK SUMMARY ==========")

    print("API health check       : SUCCESS")
    print("Warm-up                : SUCCESS")
    print("Sequential benchmark  : COMPLETED")
    print("Concurrent benchmark  : COMPLETED")
    print("Results serialization : SUCCESS")


if __name__ == "__main__":
    main()
