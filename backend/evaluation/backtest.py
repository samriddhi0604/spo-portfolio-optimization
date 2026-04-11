"""Walk-forward backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import torch

from evaluation.metrics import PortfolioMetrics


@dataclass
class Backtester:
    """Run walk-forward simulation and produce risk/return outputs."""

    model: object
    data: pd.DataFrame
    initial_capital: float = 100000.0
    transaction_cost: float = 0.0

    def run_walkforward(
        self,
        train_window: int,
        test_window: int,
        rebalance_freq: str = "weekly",
    ) -> Dict:
        """Run walk-forward backtest without look-ahead bias."""
        if rebalance_freq not in {"daily", "weekly", "biweekly", "monthly"}:
            raise ValueError("Unsupported rebalance_freq.")

        step = {"daily": 1, "weekly": 5, "biweekly": 10, "monthly": 21}[rebalance_freq]
        returns = self.data.values
        dates = self.data.index

        if hasattr(self.model, "eval"):
            self.model.eval()

        portfolio_values = [self.initial_capital]
        weights_history = []
        strategy_returns = []

        for t in range(train_window, len(returns) - test_window, step):
            hist = returns[t - train_window : t]
            future = returns[t : t + test_window]

            x_tensor = torch.tensor(hist[np.newaxis, :, :], dtype=torch.float32)
            if hasattr(self.model, "forward"):
                with torch.no_grad():
                    out = self.model(x_tensor)
                    if isinstance(out, dict) and "optimal_weights" in out:
                        weights = out["optimal_weights"][0].cpu().numpy()
                    elif isinstance(out, (tuple, list)) and len(out) > 0:
                        pred_returns = out[0]
                        if isinstance(pred_returns, torch.Tensor):
                            raw = pred_returns[0].cpu().numpy()
                            exp_shifted = np.exp(raw - np.max(raw))
                            weights = exp_shifted / (np.sum(exp_shifted) + 1e-12)
                        else:
                            weights = np.repeat(1.0 / returns.shape[1], returns.shape[1])
                    else:
                        weights = np.repeat(1.0 / returns.shape[1], returns.shape[1])
            else:
                weights = np.repeat(1.0 / returns.shape[1], returns.shape[1])

            weights_history.append(weights)
            period_returns = future @ weights
            for r in period_returns:
                cost = self.transaction_cost * abs(r)
                strategy_returns.append(float(r - cost))
                portfolio_values.append(portfolio_values[-1] * (1.0 + strategy_returns[-1]))

        strategy_returns_arr = np.asarray(strategy_returns)
        portfolio_values_arr = np.asarray(portfolio_values)
        metrics_engine = PortfolioMetrics()
        metrics = metrics_engine.compute_all_metrics(strategy_returns_arr) if len(strategy_returns_arr) > 1 else {}

        return {
            "portfolio_values": portfolio_values_arr,
            "weights_history": np.asarray(weights_history),
            "returns": strategy_returns_arr,
            "metrics": metrics,
            "dates": dates[: len(portfolio_values_arr)],
            "drawdown": self.compute_drawdown(portfolio_values_arr),
        }

    def compute_drawdown(self, portfolio_values: np.ndarray) -> np.ndarray:
        """Compute drawdown series from portfolio value path."""
        peak = np.maximum.accumulate(portfolio_values)
        return (portfolio_values - peak) / (peak + 1e-12)
