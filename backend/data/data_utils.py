"""Data preprocessing utilities for time-series and portfolio inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np


@dataclass
class DataScaler:
    """Simple scaler supporting z-score and min-max normalization."""

    method: str = "zscore"
    clip_percentile: float = 0.0

    def __post_init__(self) -> None:
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        """Fit scaler on data and return transformed values.

        Args:
            x: Input array.

        Returns:
            Scaled array.
        """
        if self.clip_percentile > 0:
            x = winsorize(x, self.clip_percentile)
        if self.method == "zscore":
            self.center_ = np.mean(x, axis=0)
            self.scale_ = np.std(x, axis=0) + 1e-8
            return (x - self.center_) / self.scale_
        if self.method == "minmax":
            x_min = np.min(x, axis=0)
            x_max = np.max(x, axis=0)
            self.center_ = x_min
            self.scale_ = (x_max - x_min) + 1e-8
            return (x - x_min) / self.scale_
        raise ValueError(f"Unknown scaling method: {self.method}")

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        """Invert transformed values back to original scale.

        Args:
            x_scaled: Transformed array.

        Returns:
            Array on original scale.
        """
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Scaler has not been fit yet.")
        return x_scaled * self.scale_ + self.center_


def winsorize(x: np.ndarray, clip_percentile: float = 0.01) -> np.ndarray:
    """Clip outliers by percentile to reduce extreme value influence.

    Args:
        x: Input array.
        clip_percentile: Tail percentile for clipping.

    Returns:
        Winsorized array.
    """
    lower = np.quantile(x, clip_percentile, axis=0)
    upper = np.quantile(x, 1.0 - clip_percentile, axis=0)
    return np.clip(x, lower, upper)


def timeseries_cross_validation(
    data: np.ndarray,
    n_splits: int = 5,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield forward-looking train and validation indices.

    Args:
        data: Time series data.
        n_splits: Number of folds.

    Yields:
        Tuple of (train_indices, validation_indices).
    """
    n = len(data)
    fold_size = n // (n_splits + 1)
    for i in range(1, n_splits + 1):
        train_end = fold_size * i
        val_end = min(train_end + fold_size, n)
        if train_end <= 1 or val_end <= train_end:
            continue
        yield np.arange(0, train_end), np.arange(train_end, val_end)


def compute_rolling_volatility(returns: np.ndarray, window: int = 252) -> np.ndarray:
    """Compute rolling volatility for each asset.

    Args:
        returns: Daily returns matrix (T, N).
        window: Rolling window size.

    Returns:
        Rolling volatility matrix.
    """
    if window <= 1 or window > returns.shape[0]:
        raise ValueError("window must be > 1 and <= number of rows in returns")
    vols = []
    for i in range(window, returns.shape[0] + 1):
        segment = returns[i - window : i]
        vols.append(np.std(segment, axis=0, ddof=1))
    return np.asarray(vols)


def compute_rolling_sharpe(returns: np.ndarray, window: int = 252, rf: float = 0.02) -> np.ndarray:
    """Compute rolling Sharpe ratio for each asset.

    Args:
        returns: Daily returns matrix (T, N).
        window: Rolling window length.
        rf: Annualized risk-free rate.

    Returns:
        Rolling Sharpe ratio matrix.
    """
    rf_daily = rf / 252.0
    sharpe_values = []
    for i in range(window, returns.shape[0] + 1):
        segment = returns[i - window : i]
        mean_excess = np.mean(segment - rf_daily, axis=0)
        std = np.std(segment, axis=0, ddof=1) + 1e-8
        sharpe_values.append(np.sqrt(252.0) * mean_excess / std)
    return np.asarray(sharpe_values)
