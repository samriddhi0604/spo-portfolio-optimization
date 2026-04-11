"""Synthetic market data generation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class SyntheticDataGenerator:
    """Generate synthetic returns for multi-asset experiments."""

    seed: int = 42

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def generate_gbm(
        self,
        n_assets: int,
        n_days: int,
        drift: float = 0.08,
        volatility: float = 0.2,
    ) -> np.ndarray:
        """Generate geometric Brownian motion daily returns.

        Args:
            n_assets: Number of assets.
            n_days: Number of time steps.
            drift: Annualized drift.
            volatility: Annualized volatility.

        Returns:
            Daily simple returns matrix with shape (n_days, n_assets).
        """
        dt = 1.0 / 252.0
        mu_dt = drift * dt
        sigma_sqrt_dt = volatility * np.sqrt(dt)
        shocks = self.rng.normal(loc=mu_dt, scale=sigma_sqrt_dt, size=(n_days, n_assets))
        return np.exp(shocks) - 1.0

    def generate_correlated_returns(
        self,
        n_assets: int,
        n_days: int,
        correlation_matrix: np.ndarray,
        volatility: float = 0.2,
    ) -> np.ndarray:
        """Generate correlated returns from a target correlation structure.

        Args:
            n_assets: Number of assets.
            n_days: Number of days.
            correlation_matrix: Positive semi-definite correlation matrix.
            volatility: Annualized volatility.

        Returns:
            Correlated daily returns matrix.
        """
        if correlation_matrix.shape != (n_assets, n_assets):
            raise ValueError("Correlation matrix shape does not match n_assets.")

        dt = 1.0 / 252.0
        cov = correlation_matrix * (volatility ** 2) * dt
        mean = np.zeros(n_assets)
        return self.rng.multivariate_normal(mean=mean, cov=cov, size=n_days)

    def generate_regime_switching(
        self,
        n_assets: int,
        n_days: int,
        regimes: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate regime-switching returns with bull, bear, and sideways dynamics.

        Args:
            n_assets: Number of assets.
            n_days: Number of days.
            regimes: Number of market regimes.

        Returns:
            Tuple of (returns, regime_labels).
        """
        if regimes < 2:
            raise ValueError("regimes must be >= 2")

        regime_labels = self.rng.integers(0, regimes, size=n_days)
        returns = np.zeros((n_days, n_assets), dtype=float)

        for i in range(n_days):
            r = regime_labels[i]
            drift = [0.12, -0.08, 0.03][r % 3]
            vol = [0.15, 0.30, 0.10][r % 3]
            returns[i] = self.generate_gbm(n_assets=n_assets, n_days=1, drift=drift, volatility=vol)[0]

        return returns, regime_labels
