"""Market data loading and preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data.synthetic_data import SyntheticDataGenerator

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - optional dependency path
    yf = None


@dataclass
class DataLoader:
    """Load, clean, and transform asset prices and returns for model training."""

    seed: int = 42
    prices_df: pd.DataFrame | None = None
    returns_df: pd.DataFrame | None = None

    def load_yfinance(self, tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
        """Load adjusted close prices from Yahoo Finance.

        Args:
            tickers: Ticker symbols.
            start_date: Start date, YYYY-MM-DD.
            end_date: End date, YYYY-MM-DD.

        Returns:
            Cleaned adjusted-close price DataFrame.
        """
        if yf is None:
            raise ImportError("yfinance is not installed. Install it or use synthetic data.")

        raw = yf.download(tickers=tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)
        if raw.empty:
            raise ValueError("No data returned from Yahoo Finance.")

        close = raw["Close"] if "Close" in raw else raw
        close = close.sort_index().ffill().bfill()
        close = close.replace([np.inf, -np.inf], np.nan).dropna(how="any")
        self.prices_df = close
        self.returns_df = close.pct_change().dropna()
        return close

    def load_synthetic(self, n_assets: int, n_days: int, start_date: str = "2015-01-01") -> pd.DataFrame:
        """Create synthetic adjusted close series for development/demo runs.

        Args:
            n_assets: Number of assets.
            n_days: Number of business days.
            start_date: Start date for the index.

        Returns:
            Synthetic price DataFrame.
        """
        gen = SyntheticDataGenerator(seed=self.seed)
        returns = gen.generate_gbm(n_assets=n_assets, n_days=n_days)
        prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
        dates = pd.bdate_range(start=start_date, periods=n_days)
        cols = [f"Asset_{i+1}" for i in range(n_assets)]
        self.prices_df = pd.DataFrame(prices, index=dates, columns=cols)
        self.returns_df = self.prices_df.pct_change().dropna()
        return self.prices_df

    def preprocess_returns(self, window: int = 252) -> Tuple[np.ndarray, pd.DataFrame]:
        """Compute rolling return windows and return frame.

        Args:
            window: Lookback window size.

        Returns:
            Tuple of (rolling_windows, returns_df).
        """
        if self.returns_df is None:
            raise RuntimeError("Returns are not available. Load data first.")
        returns = self.returns_df.values
        x = []
        for i in range(window, len(returns)):
            x.append(returns[i - window : i])
        return np.asarray(x), self.returns_df

    def compute_covariance(self, returns: np.ndarray) -> np.ndarray:
        """Compute sample covariance matrix from return observations.

        Args:
            returns: Return matrix (T, N).

        Returns:
            Covariance matrix (N, N).
        """
        return np.cov(returns, rowvar=False)

    def create_rolling_windows(self, data: np.ndarray, lookback: int = 252) -> Tuple[np.ndarray, np.ndarray]:
        """Create supervised windows for prediction.

        Args:
            data: Returns matrix (T, N).
            lookback: Input lookback length.

        Returns:
            Tuple of (X_windows, y_next_return).
        """
        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        for i in range(lookback, len(data)):
            x_list.append(data[i - lookback : i])
            y_list.append(data[i])
        return np.asarray(x_list), np.asarray(y_list)

    def get_train_val_test_split(self) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Split rolling windows into train/validation/test sets at 60/20/20.

        Returns:
            Mapping with keys train, val, test and tuple values (X, y).
        """
        if self.returns_df is None:
            raise RuntimeError("Returns are not available. Load data first.")

        x, y = self.create_rolling_windows(self.returns_df.values)
        n = len(x)
        train_end = int(0.6 * n)
        val_end = int(0.8 * n)

        return {
            "train": (x[:train_end], y[:train_end]),
            "val": (x[train_end:val_end], y[train_end:val_end]),
            "test": (x[val_end:], y[val_end:]),
        }
