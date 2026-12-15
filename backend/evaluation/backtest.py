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

    def _weights_for_window(self, hist: np.ndarray, n_assets: int) -> np.ndarray:
        """Return portfolio weights for one lookback window of returns."""
        equal_weights = np.repeat(1.0 / n_assets, n_assets)
        if not hasattr(self.model, "forward"):
            return equal_weights

        x_tensor = torch.tensor(hist[np.newaxis, :, :], dtype=torch.float32)
        with torch.no_grad():
            out = self.model(x_tensor)

        if isinstance(out, dict) and "optimal_weights" in out:
            return out["optimal_weights"][0].cpu().numpy()
        if isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
            raw = out[0][0].cpu().numpy()
            exp_shifted = np.exp(raw - np.max(raw))
            return exp_shifted / (np.sum(exp_shifted) + 1e-12)
        return equal_weights

    def run_walkforward(
        self,
        train_window: int,
        test_window: int,
        rebalance_freq: str = "weekly",
    ) -> Dict:
        """Run a rolling backtest that only looks at past data when choosing weights.

        At each rebalance date ``t`` the model sees the previous ``train_window``
        days of returns and chooses weights. Those weights are then held for
        ``min(rebalance step, test_window)`` days, so every day is counted once.
        A transaction cost proportional to turnover (sum of absolute weight
        changes) is charged on the first day after each rebalance.
        """
        if rebalance_freq not in {"daily", "weekly", "biweekly", "monthly"}:
            raise ValueError("Unsupported rebalance_freq.")

        step = {"daily": 1, "weekly": 5, "biweekly": 10, "monthly": 21}[rebalance_freq]
        hold = max(1, min(step, test_window))
        returns = self.data.values
        dates = self.data.index
        n_assets = returns.shape[1]

        if hasattr(self.model, "eval"):
            self.model.eval()

        portfolio_values = [self.initial_capital]
        weights_history = []
        strategy_returns = []
        day_indices: list[int] = []
        previous_weights: np.ndarray | None = None

        for t in range(train_window, len(returns) - hold + 1, step):
            hist = returns[t - train_window : t]
            future = returns[t : t + hold]
            weights = self._weights_for_window(hist, n_assets)
            weights_history.append(weights)

            # Turnover: buying the first portfolio from cash counts as trading 100%.
            turnover = float(np.sum(np.abs(weights - previous_weights))) if previous_weights is not None else float(np.sum(np.abs(weights)))
            previous_weights = weights

            period_returns = future @ weights
            for i, r in enumerate(period_returns):
                net = float(r) - (self.transaction_cost * turnover if i == 0 else 0.0)
                strategy_returns.append(net)
                portfolio_values.append(portfolio_values[-1] * (1.0 + net))
                day_indices.append(t + i)

        strategy_returns_arr = np.asarray(strategy_returns)
        portfolio_values_arr = np.asarray(portfolio_values)
        metrics_engine = PortfolioMetrics()
        metrics = metrics_engine.compute_all_metrics(strategy_returns_arr) if len(strategy_returns_arr) > 1 else {}

        # One date per portfolio value: the day before the first trade, then each day held.
        if day_indices:
            value_dates = [dates[train_window - 1]] + [dates[i] for i in day_indices]
        else:
            value_dates = [dates[0]]

        return {
            "portfolio_values": portfolio_values_arr,
            "weights_history": np.asarray(weights_history),
            "returns": strategy_returns_arr,
            "metrics": metrics,
            "dates": value_dates,
            "drawdown": self.compute_drawdown(portfolio_values_arr),
        }

    def compute_drawdown(self, portfolio_values: np.ndarray) -> np.ndarray:
        """Compute drawdown series from portfolio value path."""
        peak = np.maximum.accumulate(portfolio_values)
        return (portfolio_values - peak) / (peak + 1e-12)
