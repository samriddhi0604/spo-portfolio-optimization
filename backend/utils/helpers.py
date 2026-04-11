"""General helper functions used across the backend."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility across numpy, torch, and random.

    Args:
        seed: Seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def annualize_return(daily_returns: np.ndarray, trading_days: int = 252) -> float:
    """Convert daily average return to annualized return.

    Args:
        daily_returns: Array of daily returns.
        trading_days: Number of trading days in a year.

    Returns:
        Annualized return.
    """
    return float(np.mean(daily_returns) * trading_days)


def annualize_volatility(daily_returns: np.ndarray, trading_days: int = 252) -> float:
    """Convert daily volatility to annualized volatility.

    Args:
        daily_returns: Array of daily returns.
        trading_days: Number of trading days in a year.

    Returns:
        Annualized volatility.
    """
    return float(np.std(daily_returns, ddof=1) * np.sqrt(trading_days))
