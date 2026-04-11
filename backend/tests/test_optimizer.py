"""Tests for optimizer module."""

from __future__ import annotations

import numpy as np

from models.optimizer import PortfolioOptimizer


def test_mean_variance_weights_sum_to_one() -> None:
    np.random.seed(0)
    returns = np.random.randn(200, 5) * 0.01
    cov = np.cov(returns, rowvar=False)
    opt = PortfolioOptimizer(max_weight=0.8)
    result = opt.optimize_mean_variance(returns, cov)
    weights = result["weights"]
    assert np.isclose(weights.sum(), 1.0, atol=1e-3)
    assert np.all(weights >= -1e-6)
