"""
config.py
---------
Pydantic BaseSettings for the inference API.
Values are loaded from environment variables and/or a .env file.
"""

import torch
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings resolved from environment variables / .env file.

    Priority order (highest → lowest):
        1. Environment variables set in the shell
        2. Variables in .env file
        3. Default values defined below
    """

    # ── Model ──────────────────────────────────────────────────
    MODEL_PATH: str = Field(default="best_model/", description="Path to saved model directory")
    MAX_LENGTH: int = Field(default=128, description="Max tokenization length")
    BATCH_SIZE: int = Field(default=1, description="Inference batch size")

    # ── Compute ────────────────────────────────────────────────
    DEVICE: str = Field(
        default="cuda" if torch.cuda.is_available() else "cpu",
        description="Inference device: 'cuda' or 'cpu'",
    )

    # ── App metadata ───────────────────────────────────────────
    APP_NAME: str = Field(
        default="YouTube Sentiment Analysis API",
        description="Human-readable application name",
    )
    VERSION: str = Field(default="1.0.0", description="API version string")

    # ── Server ─────────────────────────────────────────────────
    API_HOST: str = Field(default="0.0.0.0", description="Uvicorn host")
    API_PORT: int = Field(default=8000, description="Uvicorn port")

    # Read from .env file if present
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


# Singleton instance — import this in other modules
settings = Settings()
