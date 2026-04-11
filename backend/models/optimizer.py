"""Portfolio optimization routines using cvxpy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cvxpy as cp
import numpy as np


@dataclass
class PortfolioOptimizer:
    """Convex optimization-based portfolio allocation methods."""

    risk_free_rate: float = 0.02
    long_only: bool = True
    max_weight: float = 0.2
    min_weight: float = 0.0
    turnover_penalty: float = 0.0
    previous_weights: np.ndarray | None = None

    def add_constraints(
        self,
        long_only: bool = True,
        max_weight: float = 0.2,
        turnover_penalty: float = 0.0,
    ) -> None:
        """Update solver constraints and penalties."""
        self.long_only = long_only
        self.max_weight = max_weight
        self.turnover_penalty = turnover_penalty

    def _base_constraints(self, w: cp.Variable) -> list[cp.Constraint]:
        constraints = [cp.sum(w) == 1.0, w <= self.max_weight]
        if self.long_only:
            constraints.append(w >= self.min_weight)
        return constraints

    def optimize_mean_variance(
        self,
        returns: np.ndarray,
        cov: np.ndarray,
        target_return: float | None = None,
    ) -> Dict[str, np.ndarray | float]:
        """Solve Markowitz mean-variance optimization with optional target return."""
        n = cov.shape[0]
        mu = returns.mean(axis=0) if returns.ndim == 2 else returns
        w = cp.Variable(n)

        objective = cp.quad_form(w, cov)
        constraints = self._base_constraints(w)
        if target_return is not None:
            constraints.append(mu @ w >= target_return)

        if self.previous_weights is not None and self.turnover_penalty > 0:
            objective += self.turnover_penalty * cp.norm1(w - self.previous_weights)

        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver=cp.SCS, verbose=False)
        if w.value is None:
            raise RuntimeError("Mean-variance optimization failed.")

        weights = np.asarray(w.value).reshape(-1)
        port_return = float(mu @ weights)
        port_vol = float(np.sqrt(weights.T @ cov @ weights + 1e-12))
        sharpe = (port_return - self.risk_free_rate / 252.0) / (port_vol + 1e-12)
        self.previous_weights = weights
        return {
            "weights": weights,
            "return": port_return,
            "volatility": port_vol,
            "sharpe": float(sharpe),
        }

    def optimize_risk_parity(self, cov: np.ndarray) -> np.ndarray:
        """Approximate risk-parity by minimizing squared risk contributions gap."""
        n = cov.shape[0]
        w = cp.Variable(n)
        rc = cp.multiply(w, cov @ w)
        avg_rc = cp.sum(rc) / n
        objective = cp.sum_squares(rc - avg_rc)
        problem = cp.Problem(cp.Minimize(objective), self._base_constraints(w))
        problem.solve(solver=cp.SCS, verbose=False)
        if w.value is None:
            raise RuntimeError("Risk parity optimization failed.")
        return np.asarray(w.value).reshape(-1)

    def optimize_mean_cvar(self, returns: np.ndarray, confidence_level: float = 0.95) -> np.ndarray:
        """Optimize mean-CVaR with scenario-based linear programming.

        Args:
            returns: Scenario returns matrix (T, N).
            confidence_level: Confidence level for CVaR.

        Returns:
            Optimal portfolio weights.
        """
        scenarios, n_assets = returns.shape
        w = cp.Variable(n_assets)
        alpha = cp.Variable()
        z = cp.Variable(scenarios)

        losses = -returns @ w
        cvar = alpha + (1.0 / ((1.0 - confidence_level) * scenarios)) * cp.sum(z)
        expected_return = cp.sum(returns @ w) / scenarios

        objective = cp.Minimize(cvar - 0.1 * expected_return)
        constraints = self._base_constraints(w)
        constraints.extend([z >= 0, z >= losses - alpha])

        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.SCS, verbose=False)
        if w.value is None:
            raise RuntimeError("Mean-CVaR optimization failed.")
        return np.asarray(w.value).reshape(-1)
