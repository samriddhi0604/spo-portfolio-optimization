"""Tests for data utility functions."""

from __future__ import annotations

import numpy as np

from data.data_utils import DataScaler, compute_rolling_volatility


def test_scaler_fit_inverse() -> None:
    x = np.random.randn(100, 3)
    scaler = DataScaler(method="zscore")
    x_scaled = scaler.fit_transform(x)
    x_restored = scaler.inverse_transform(x_scaled)
    assert x_scaled.shape == x.shape
    assert np.allclose(np.mean(x_scaled, axis=0), 0.0, atol=1e-1)
    assert np.allclose(x, x_restored, atol=1e-5)


def test_rolling_volatility_shape() -> None:
    r = np.random.randn(300, 4) * 0.01
    vol = compute_rolling_volatility(r, window=50)
    assert vol.shape == (251, 4)
