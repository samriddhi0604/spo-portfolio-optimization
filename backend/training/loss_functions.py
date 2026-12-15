"""Loss functions for SPO and baseline training."""

from __future__ import annotations

import torch


def batch_covariance_target(future_returns: torch.Tensor) -> torch.Tensor:
    """Covariance of a batch of next-period returns, repeated once per sample.

    Used as the covariance target for the prediction loss. A batch of fewer than
    two samples has no covariance, so a small diagonal matrix is used instead.
    """
    batch, n_assets = future_returns.shape
    if batch < 2:
        cov = torch.eye(n_assets, device=future_returns.device) * 1e-4
    else:
        cov = torch.cov(future_returns.T)
    return cov.unsqueeze(0).repeat(batch, 1, 1)


def prediction_loss(
    predicted_returns: torch.Tensor,
    true_returns: torch.Tensor,
    predicted_cov: torch.Tensor,
    true_cov: torch.Tensor,
) -> torch.Tensor:
    """Compute combined return MSE and covariance Frobenius losses."""
    ret_loss = torch.mean((predicted_returns - true_returns) ** 2)
    cov_loss = torch.mean((predicted_cov - true_cov) ** 2)
    return ret_loss + cov_loss


def decision_loss(optimal_weights: torch.Tensor, future_returns: torch.Tensor) -> torch.Tensor:
    """Compute negative Sharpe-style decision loss using realized returns."""
    portfolio_returns = torch.sum(optimal_weights * future_returns, dim=-1)
    mean_ret = torch.mean(portfolio_returns)
    vol = torch.std(portfolio_returns) + 1e-8
    sharpe = mean_ret / vol
    return -sharpe


def spo_loss(
    prediction_loss_value: torch.Tensor,
    decision_loss_value: torch.Tensor,
    lambda_pred: float = 0.5,
    lambda_decision: float = 0.5,
) -> torch.Tensor:
    """Weighted combination of prediction and decision losses."""
    return lambda_pred * prediction_loss_value + lambda_decision * decision_loss_value
