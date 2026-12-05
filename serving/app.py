
"""
FRAUD DETECTION REST API
========================

FastAPI inference application.

Endpoints:
    GET  /health
    POST /predict

The application loads the previously serialized
XGBoost pipeline and decision threshold.

No model training takes place during API execution.
"""

from pathlib import Path
import logging

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException

from .schemas import (
    TransactionRequest,
    PredictionResponse,
    HealthResponse,
    FEATURE_NAMES
)


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

MODEL_PATH = (
    ARTIFACT_DIR / "fraud_detection_pipeline.joblib"
)

MODEL_NAME = "XGBoost"

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# =========================================================
# 2. APPLICATION INITIALIZATION
# =========================================================

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description=(
        "Production-style REST API for identifying "
        "potentially fraudulent credit card transactions."
    ),
    version="1.0.0"
)


# Global model references
model = None
decision_threshold = None
model_loaded = False


# =========================================================
# 3. LOAD SERIALIZED MODEL
# =========================================================

def load_model_artifact():
    """
    Load the fitted model pipeline and threshold.

    Model is loaded once and retained in memory.
    """

    global model
    global decision_threshold
    global model_loaded

    try:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {MODEL_PATH}"
            )

        model_artifact = joblib.load(MODEL_PATH)

        model = model_artifact["pipeline"]

        decision_threshold = float(
            model_artifact["threshold"]
        )

        if not 0 <= decision_threshold <= 1:
            raise ValueError("Invalid decision threshold.")

        if not callable(getattr(model, "predict_proba", None)):
            raise ValueError(
                "Loaded model does not support predict_proba."
            )

        model_loaded = True

        logger.info(
            "Model loaded successfully. Threshold: %.4f",
            decision_threshold
        )

    except Exception:

        model = None
        decision_threshold = None
        model_loaded = False

        logger.exception("Model initialization failed.")


# =========================================================
# 4. APPLICATION STARTUP
# =========================================================

@app.on_event("startup")
def startup_event():

    logger.info("Starting Fraud Detection API...")

    load_model_artifact()


# =========================================================
# 5. HEALTH CHECK ENDPOINT
# =========================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"]
)
def health_check():
    """
    Check API and model availability.
    """

    if not model_loaded:

        raise HTTPException(
            status_code=503,
            detail="Model is unavailable."
        )

    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=MODEL_NAME
    )


# =========================================================
# 6. PREDICTION ENDPOINT
# =========================================================

@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Inference"]
)
def predict_transaction(request: TransactionRequest):
    """
    Predict whether a credit card transaction is fraudulent.

    Input:
        Exactly 30 numerical transaction features.

    Output:
        Fraud probability and binary classification.
    """

    if not model_loaded or model is None:

        logger.error(
            "Prediction rejected: model unavailable."
        )

        raise HTTPException(
            status_code=503,
            detail="Fraud detection model is unavailable."
        )

    try:

        # -------------------------------------------------
        # Step 1: Arrange input features in training order
        # -------------------------------------------------

        feature_values = {
            name: request.features[name]
            for name in FEATURE_NAMES
        }

        input_df = pd.DataFrame(
            [feature_values],
            columns=FEATURE_NAMES
        )

        # -------------------------------------------------
        # Step 2: Generate fraud probability
        # -------------------------------------------------

        fraud_probability = float(
            model.predict_proba(input_df)[0, 1]
        )

        # -------------------------------------------------
        # Step 3: Apply frozen decision threshold
        # -------------------------------------------------

        if fraud_probability >= decision_threshold:

            prediction = "FRAUD"

        else:

            prediction = "GENUINE"

        logger.info(
            "Prediction completed | Probability: %.6f | Result: %s",
            fraud_probability,
            prediction
        )

        # -------------------------------------------------
        # Step 4: Return structured response
        # -------------------------------------------------

        return PredictionResponse(

            prediction=prediction,

            fraud_probability=fraud_probability,

            decision_threshold=decision_threshold,

            model_name=MODEL_NAME,

            status="success"
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Unexpected inference failure."
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error."
        )


# =========================================================
# 7. LOCAL EXECUTION
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=False
    )
