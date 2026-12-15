"""FastAPI routes for training, prediction, and backtesting."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Dict, List, Literal

import numpy as np
import pandas as pd
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import settings
from data.data_loader import DataLoader
from evaluation.backtest import Backtester
from models.baseline_model import TraditionalPredictor
from models.optimizer import PortfolioOptimizer
from models.predictive_model import ReturnsCovariancePredictor
from models.spo_model import SmartPredictThenOptimize
from training.trainer import SPOTrainer


api_router = APIRouter()


class TrainRequest(BaseModel):
    """Payload for training endpoint."""

    dataset: Literal["synthetic", "yfinance"] = "synthetic"
    n_assets: int = Field(default=10, ge=2, le=50)
    epochs: int = Field(default=10, ge=1, le=500)
    lambda_pred: float = Field(default=0.5, ge=0.0, le=1.0)
    lambda_decision: float = Field(default=0.5, ge=0.0, le=1.0)


class PredictRequest(BaseModel):
    """Payload for predict endpoint."""

    historical_returns: List[List[float]]


class BacktestRequest(BaseModel):
    """Payload for backtest endpoint."""

    model_type: Literal["spo", "baseline"] = "spo"
    train_window: int = 252
    test_window: int = 21
    rebalance_freq: Literal["daily", "weekly", "biweekly", "monthly"] = "weekly"


@dataclass
class RuntimeState:
    """In-memory cache for models and run outputs."""

    jobs: Dict[str, Dict]
    latest_data: pd.DataFrame | None = None
    spo_model: SmartPredictThenOptimize | None = None
    baseline_model: TraditionalPredictor | None = None
    trainer: SPOTrainer | None = None


STATE = RuntimeState(jobs={})


def _build_models(n_assets: int, lookback: int = 252) -> tuple[SmartPredictThenOptimize, TraditionalPredictor]:
    input_dim = lookback * n_assets
    predictor = ReturnsCovariancePredictor(input_dim=input_dim, n_assets=n_assets, hidden_dim=settings.HIDDEN_DIM)
    optimizer = PortfolioOptimizer(risk_free_rate=settings.RISK_FREE_RATE, max_weight=settings.MAX_WEIGHT)
    spo_model = SmartPredictThenOptimize(predictor=predictor, optimizer=optimizer)
    baseline_model = TraditionalPredictor(input_dim=input_dim, n_assets=n_assets, hidden_dim=settings.HIDDEN_DIM)
    return spo_model, baseline_model


@api_router.post("/train")
async def train_models(request: TrainRequest) -> Dict:
    """Train SPO and baseline models and cache the run metadata."""
    try:
        loader = DataLoader(seed=settings.SEED)
        if request.dataset == "synthetic":
            df = loader.load_synthetic(n_assets=request.n_assets, n_days=1800)
        else:
            tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA", "JPM", "XOM", "UNH"][: request.n_assets]
            df = loader.load_yfinance(tickers=tickers, start_date="2017-01-01", end_date="2024-12-31")

        splits = loader.get_train_val_test_split()
        x_train, y_train = splits["train"]
        x_val, y_val = splits["val"]

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(x_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32),
            ),
            batch_size=settings.BATCH_SIZE,
            shuffle=True,
        )
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(x_val, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32),
            ),
            batch_size=settings.BATCH_SIZE,
            shuffle=False,
        )

        spo_model, baseline_model = _build_models(n_assets=request.n_assets)
        spo_model.loss_weights.prediction = request.lambda_pred
        spo_model.loss_weights.decision = request.lambda_decision

        trainer = SPOTrainer(
            spo_model=spo_model,
            baseline_model=baseline_model,
            config={
                "learning_rate": settings.LEARNING_RATE,
                "weight_decay": settings.WEIGHT_DECAY,
                "patience": settings.EARLY_STOPPING_PATIENCE,
            },
        )
        history = trainer.train(train_loader, val_loader, epochs=request.epochs)

        job_id = str(uuid.uuid4())
        STATE.jobs[job_id] = {
            "type": "training",
            "history": history,
            "n_assets": request.n_assets,
        }
        STATE.latest_data = df.pct_change().dropna()
        STATE.spo_model = spo_model
        STATE.baseline_model = baseline_model
        STATE.trainer = trainer
        return {"job_id": job_id, "history": history}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}") from exc


@api_router.post("/predict")
async def predict_portfolio(request: PredictRequest) -> Dict:
    """Predict portfolio weights from historical return window."""
    if STATE.spo_model is None:
        raise HTTPException(status_code=400, detail="Model not trained yet.")
    try:
        hist = np.asarray(request.historical_returns, dtype=np.float32)
        if hist.ndim != 2:
            raise ValueError("historical_returns must be 2D [lookback, n_assets].")
        x = torch.tensor(hist[np.newaxis, :, :], dtype=torch.float32)
        with torch.no_grad():
            out = STATE.spo_model(x)
        return {
            "weights": out["optimal_weights"][0].cpu().numpy().tolist(),
            "return": float(out["portfolio_return"][0].item()),
            "volatility": float(out["portfolio_volatility"][0].item()),
            "sharpe_ratio": float(out["sharpe_ratio"][0].item()),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@api_router.post("/backtest")
async def run_backtest(request: BacktestRequest) -> Dict:
    """Run walk-forward backtest for selected model."""
    if STATE.latest_data is None:
        raise HTTPException(status_code=400, detail="No dataset available. Train first.")
    if request.model_type == "spo" and STATE.spo_model is None:
        raise HTTPException(status_code=400, detail="SPO model not trained.")
    if request.model_type == "baseline" and STATE.baseline_model is None:
        raise HTTPException(status_code=400, detail="Baseline model not trained.")

    model = STATE.spo_model if request.model_type == "spo" else STATE.baseline_model
    backtester = Backtester(
        model=model,
        data=STATE.latest_data,
        transaction_cost=settings.TRANSACTION_COST,
    )
    results = backtester.run_walkforward(
        train_window=request.train_window,
        test_window=request.test_window,
        rebalance_freq=request.rebalance_freq,
    )
    job_id = str(uuid.uuid4())
    payload = {
        "portfolio_values": results["portfolio_values"].tolist(),
        "weights_history": results["weights_history"].tolist(),
        "returns": results["returns"].tolist(),
        "metrics": results["metrics"],
        "dates": [d.isoformat() for d in results["dates"]],
        "drawdown": results["drawdown"].tolist(),
    }
    STATE.jobs[job_id] = {"type": "backtest", "model": request.model_type, "results": payload}
    return {"job_id": job_id, "results": payload}


@api_router.get("/results/{job_id}")
async def get_results(job_id: str) -> Dict:
    """Return cached result payload for a given job ID."""
    if job_id not in STATE.jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    return STATE.jobs[job_id]


@api_router.get("/metrics")
async def get_metrics() -> Dict:
    """Return latest training metrics summary."""
    if STATE.trainer is None:
        raise HTTPException(status_code=400, detail="No training run available.")
    return {"history": STATE.trainer.history}


@api_router.get("/health")
async def health_check() -> Dict[str, str]:
    """Liveness and basic service health endpoint."""
    return {"status": "ok"}
