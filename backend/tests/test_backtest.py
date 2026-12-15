"""Tests for the walk-forward backtester: no double counting, honest costs, trained baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import TensorDataset

from evaluation.backtest import Backtester
from models.baseline_model import TraditionalPredictor
from models.optimizer import PortfolioOptimizer
from models.predictive_model import ReturnsCovariancePredictor
from models.spo_model import SmartPredictThenOptimize
from training.trainer import SPOTrainer


class EqualWeightModel:
    """Stand-in model that always returns equal weights."""

    def __init__(self, n_assets: int) -> None:
        self.n_assets = n_assets

    def eval(self) -> None:
        pass

    def forward(self, x: torch.Tensor) -> dict:
        w = torch.full((x.shape[0], self.n_assets), 1.0 / self.n_assets)
        return {"optimal_weights": w}

    __call__ = forward


def _constant_returns(days: int = 100, n_assets: int = 3, daily: float = 0.001) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame(np.full((days, n_assets), daily), index=idx)


def test_every_day_is_counted_once() -> None:
    # Weekly rebalance with a 21-day test window used to count each day about 4 times.
    data = _constant_returns(days=100)
    bt = Backtester(model=EqualWeightModel(3), data=data)
    result = bt.run_walkforward(train_window=10, test_window=21, rebalance_freq="weekly")

    # Rebalances at t = 10, 15, ..., 95 -> 18 blocks of 5 days = 90 distinct days.
    assert len(result["returns"]) == 90
    assert len(result["portfolio_values"]) == 91
    assert len(result["dates"]) == len(result["portfolio_values"])
    expected = 100000.0 * (1.001 ** 90)
    assert np.isclose(result["portfolio_values"][-1], expected, rtol=1e-6)


def test_transaction_cost_is_charged_on_turnover_only() -> None:
    data = _constant_returns(days=60)
    bt = Backtester(model=EqualWeightModel(3), data=data, transaction_cost=0.01)
    result = bt.run_walkforward(train_window=10, test_window=5, rebalance_freq="weekly")

    returns = result["returns"]
    # First rebalance buys the whole portfolio (turnover 1.0); later ones change nothing.
    assert np.isclose(returns[0], 0.001 - 0.01)
    assert np.allclose(returns[1:], 0.001)


def test_baseline_is_trained_by_the_trainer() -> None:
    torch.manual_seed(0)
    n_assets, lookback, samples = 3, 20, 64
    x = torch.randn(samples, lookback, n_assets) * 0.01
    y = torch.randn(samples, n_assets) * 0.01
    loader = TorchDataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

    input_dim = lookback * n_assets
    spo = SmartPredictThenOptimize(
        predictor=ReturnsCovariancePredictor(input_dim, n_assets, hidden_dim=16),
        optimizer=PortfolioOptimizer(),
    )
    baseline = TraditionalPredictor(input_dim, n_assets, hidden_dim=16)
    before = [p.detach().clone() for p in baseline.parameters()]

    trainer = SPOTrainer(spo, baseline, config={"learning_rate": 1e-2})
    history = trainer.train(loader, loader, epochs=2)

    changed = any(not torch.equal(b, p.detach()) for b, p in zip(before, baseline.parameters()))
    assert changed, "baseline parameters never changed, so it was not trained"
    assert any(v > 0 for v in history["baseline_loss"])
