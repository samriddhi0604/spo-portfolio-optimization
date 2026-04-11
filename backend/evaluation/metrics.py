"""Portfolio performance metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class PortfolioMetrics:
    """Compute common risk-adjusted and downside portfolio metrics."""

    trading_days: int = 252

    def sharpe_ratio(self, returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        rf_daily = risk_free_rate / self.trading_days
        excess = returns - rf_daily
        return float(np.sqrt(self.trading_days) * np.mean(excess) / (np.std(excess, ddof=1) + 1e-8))

    def sortino_ratio(self, returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        rf_daily = risk_free_rate / self.trading_days
        downside = returns[returns < rf_daily] - rf_daily
        downside_std = np.std(downside, ddof=1) if downside.size > 1 else 1e-8
        return float(np.sqrt(self.trading_days) * np.mean(returns - rf_daily) / (downside_std + 1e-8))

    def max_drawdown(self, returns: np.ndarray) -> float:
        cumulative = np.cumprod(1.0 + returns)
        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak) / (peak + 1e-12)
        return float(np.min(drawdown))

    def calmar_ratio(self, returns: np.ndarray) -> float:
        ann_return = float(np.mean(returns) * self.trading_days)
        mdd = abs(self.max_drawdown(returns)) + 1e-8
        return ann_return / mdd

    def cvar(self, returns: np.ndarray, confidence_level: float = 0.95) -> float:
        var_threshold = np.quantile(returns, 1.0 - confidence_level)
        tail_losses = returns[returns <= var_threshold]
        return float(np.mean(tail_losses)) if tail_losses.size > 0 else 0.0

    def information_ratio(self, strategy_returns: np.ndarray, benchmark_returns: np.ndarray) -> float:
        diff = strategy_returns - benchmark_returns
        return float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-8) * np.sqrt(self.trading_days))

    def win_rate(self, returns: np.ndarray) -> float:
        return float(np.mean(returns > 0.0))

    def compute_all_metrics(self, returns: np.ndarray) -> Dict[str, float]:
        """Compute a standard metrics bundle for strategy returns."""
        return {
            "sharpe_ratio": self.sharpe_ratio(returns),
            "sortino_ratio": self.sortino_ratio(returns),
            "max_drawdown": self.max_drawdown(returns),
            "calmar_ratio": self.calmar_ratio(returns),
            "cvar_95": self.cvar(returns, confidence_level=0.95),
            "annual_return": float(np.mean(returns) * self.trading_days),
            "annual_volatility": float(np.std(returns, ddof=1) * np.sqrt(self.trading_days)),
            "win_rate": self.win_rate(returns),
        }
