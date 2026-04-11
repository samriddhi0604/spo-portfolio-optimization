"""Centralized configuration for the SPO portfolio optimizer backend."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Application configuration loaded from environment with safe defaults."""

    ENV: str = os.getenv("ENV", "dev")
    DEBUG: bool = os.getenv("DEBUG", "true").lower() == "true"

    # Model
    HIDDEN_DIM: int = int(os.getenv("HIDDEN_DIM", "256"))
    DROPOUT: float = float(os.getenv("DROPOUT", "0.3"))
    N_LAYERS: int = int(os.getenv("N_LAYERS", "4"))

    # Training
    LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "0.001"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "32"))
    EPOCHS: int = int(os.getenv("EPOCHS", "50"))
    EARLY_STOPPING_PATIENCE: int = int(os.getenv("EARLY_STOPPING_PATIENCE", "10"))
    WEIGHT_DECAY: float = float(os.getenv("WEIGHT_DECAY", "0.0001"))
    SEED: int = int(os.getenv("SEED", "42"))

    # Portfolio
    RISK_FREE_RATE: float = float(os.getenv("RISK_FREE_RATE", "0.02"))
    TRANSACTION_COST: float = float(os.getenv("TRANSACTION_COST", "0.001"))
    MAX_WEIGHT: float = float(os.getenv("MAX_WEIGHT", "0.2"))
    MIN_WEIGHT: float = float(os.getenv("MIN_WEIGHT", "0.0"))

    # SPO Loss
    LAMBDA_PREDICTION: float = float(os.getenv("LAMBDA_PREDICTION", "0.5"))
    LAMBDA_DECISION: float = float(os.getenv("LAMBDA_DECISION", "0.5"))

    # Data
    LOOKBACK_WINDOW: int = int(os.getenv("LOOKBACK_WINDOW", "252"))
    FORECAST_HORIZON: int = int(os.getenv("FORECAST_HORIZON", "21"))
    DEFAULT_N_ASSETS: int = int(os.getenv("DEFAULT_N_ASSETS", "10"))


settings = Config()
