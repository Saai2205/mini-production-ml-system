"""FastAPI fraud scoring service.  Run: uvicorn serving.app:app --port 8000"""
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.schemas import Health, Prediction, Transaction

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fraud-api")
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib"
# Used only if the model never loaded, so no training statistic is available.
FALLBACK_AMOUNT = 1000.0


def load_bundle():
    path = Path(os.getenv("MODEL_PATH", DEFAULT_MODEL))
    try:
        bundle = joblib.load(path)
        # Single-row requests are faster without thread-pool overhead.
        model = bundle["pipeline"].named_steps["model"]
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        log.info("Loaded %s version %s", bundle["model_name"], bundle["version"])
        return bundle
    except Exception:
        log.exception("Model load failed from %s; serving in degraded mode", path)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()
    yield


app = FastAPI(title="Credit Card Fraud Detection API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_payload(request: Request, exc: RequestValidationError):
    # Raw input is omitted: it may hold NaN (not JSON serialisable) or sensitive values.
    errors = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
    log.warning("Rejected payload on %s: %d error(s)", request.url.path, len(errors))
    return JSONResponse(status_code=422, content={"error": "invalid_payload", "details": errors})


@app.get("/health", response_model=Health)
def health():
    bundle = app.state.bundle
    return Health(status="ok" if bundle else "degraded", model_loaded=bundle is not None,
                  model_version=bundle["version"] if bundle else None)


def fallback(amount: float, bundle) -> Prediction:
    """Heuristic backup: send unusually large amounts to manual review, approve the rest."""
    limit = bundle["amount_p99"] if bundle else FALLBACK_AMOUNT
    return Prediction(fraud_probability=None, is_fraud=None,
                      decision="review" if amount > limit else "approve",
                      degraded=True, model_version=bundle["version"] if bundle else None)


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    start = time.perf_counter()
    bundle = app.state.bundle
    if bundle is None:
        return fallback(tx.Amount, None)
    try:
        row = pd.DataFrame([tx.model_dump()])[bundle["features"]]
        prob = float(bundle["pipeline"].predict_proba(row)[0, 1])
    except Exception:
        log.exception("Scoring failed; using fallback")
        return fallback(tx.Amount, bundle)
    flagged = prob >= bundle["threshold"]
    log.info("scored prob=%.4f flagged=%s latency_ms=%.2f",
             prob, flagged, (time.perf_counter() - start) * 1000)
    return Prediction(fraud_probability=prob, is_fraud=flagged,
                      decision="block" if flagged else "approve",
                      degraded=False, model_version=bundle["version"])
