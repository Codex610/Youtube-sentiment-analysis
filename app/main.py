"""
main.py
-------
FastAPI application for YouTube Comment Sentiment Analysis.

Endpoints
---------
GET  /          → welcome message
GET  /health    → HealthResponse (model loaded, device)
POST /predict   → PredictRequest → PredictResponse

Features
--------
- Model loaded once at startup via lifespan context manager
- CORS middleware (permissive for demo; tighten for production)
- Request logging middleware
- Global exception handler returning RFC-7807 style JSON errors
- OpenAPI docs at /docs and /redoc
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.predict import SentimentPredictor
from app.schemas import HealthResponse, PredictRequest, PredictResponse

logger = logging.getLogger("uvicorn.error")

# ──────────────────────────────────────────────────────────────
# Global predictor instance (set during startup)
# ──────────────────────────────────────────────────────────────

predictor: SentimentPredictor | None = None


# ──────────────────────────────────────────────────────────────
# Lifespan — load model once at startup, release at shutdown
# ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model before the first request is served."""
    global predictor
    logger.info("Loading model from %s on device=%s …", settings.MODEL_PATH, settings.DEVICE)
    try:
        predictor = SentimentPredictor(
            model_path=settings.MODEL_PATH,
            device=settings.DEVICE,
            max_length=settings.MAX_LENGTH,
        )
        logger.info("Model loaded successfully.")
    except FileNotFoundError as exc:
        # Log the error but don't crash — /health will report model_loaded=False
        logger.error("Model NOT loaded: %s", exc)
        predictor = None

    yield  # Application is running

    # Cleanup (if needed)
    logger.info("Shutting down. Releasing model resources.")
    predictor = None


# ──────────────────────────────────────────────────────────────
# App creation
# ──────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description=(
        "Fine-tuned DistilBERT model that classifies YouTube comments as "
        "**positive**, **neutral**, or **negative**."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS middleware ────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ─────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log method, path, status code, and latency for every request."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s → %d  (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


# ── Global exception handler ───────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a structured JSON error for unhandled exceptions."""
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": str(exc),
            "path": str(request.url.path),
        },
    )


# ──────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────

@app.get("/", summary="Welcome", tags=["General"])
async def root() -> dict[str, Any]:
    """Welcome message and quick-start hint."""
    return {
        "message": f"Welcome to the {settings.APP_NAME}!",
        "version": settings.VERSION,
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["General"],
)
async def health() -> HealthResponse:
    """
    Returns the service status and whether the model is loaded.
    Useful for Docker / Kubernetes liveness probes.
    """
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None and predictor.model_loaded,
        device=predictor.device_str if predictor else settings.DEVICE,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Predict sentiment",
    tags=["Prediction"],
)
async def predict(request: PredictRequest) -> PredictResponse:
    """
    Classify the sentiment of a YouTube comment.

    - **label**: `positive`, `neutral`, or `negative`
    - **confidence**: probability of the predicted class
    - **scores**: probabilities for all three classes
    - **inference_time_ms**: end-to-end latency in ms
    """
    if predictor is None or not predictor.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please check server logs.",
        )

    try:
        response = predictor.predict(request.text)
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")

    return response


# ──────────────────────────────────────────────────────────────
# Dev entry point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
        log_level="info",
    )
