"""
schemas.py
----------
Pydantic v2 request / response models for the FastAPI app.
"""

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────────────────────
# Request schemas
# ──────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Input payload for the /predict endpoint."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=512,
        description="YouTube comment text to classify",
        examples=["This video is absolutely amazing, best I've seen all year!"],
    )


# ──────────────────────────────────────────────────────────────
# Response schemas
# ──────────────────────────────────────────────────────────────

class PredictResponse(BaseModel):
    """Output of the /predict endpoint."""

    label: str = Field(
        ...,
        description="Predicted sentiment class: 'positive', 'neutral', or 'negative'",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of the predicted class",
    )
    scores: dict[str, float] = Field(
        ...,
        description="Softmax probabilities for all three classes",
    )
    inference_time_ms: float = Field(
        ...,
        description="End-to-end inference latency in milliseconds",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "label": "positive",
                    "confidence": 0.92,
                    "scores": {"negative": 0.03, "neutral": 0.05, "positive": 0.92},
                    "inference_time_ms": 45.3,
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str = Field(default="ok", description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded and ready")
    device: str = Field(..., description="Compute device in use (cpu / cuda)")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"status": "ok", "model_loaded": True, "device": "cpu"}
            ]
        }
    }
