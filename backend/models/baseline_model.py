"""Traditional two-stage predictor then optimizer baseline."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from models.optimizer import PortfolioOptimizer
from models.predictive_model import ReturnsCovariancePredictor
from training.loss_functions import batch_covariance_target, prediction_loss


class TraditionalPredictor(nn.Module):
    """Baseline pipeline using MSE training followed by optimization."""

    def __init__(self, input_dim: int, n_assets: int, hidden_dim: int = 256):
        """Initialize baseline predictor and optimizer.

        Args:
            input_dim: Flattened input size.
            n_assets: Number of assets.
            hidden_dim: Hidden width.
        """
        super().__init__()
        self.predictor = ReturnsCovariancePredictor(input_dim, n_assets, hidden_dim=hidden_dim)
        self.optimizer_layer = PortfolioOptimizer()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through prediction network.

        Accepts either flattened input `(batch, input_dim)` or
        windowed input `(batch, lookback, n_assets)`.
        """
        if x.ndim == 3:
            b, l, n = x.shape
            x = x.reshape(b, l * n)
        return self.predictor(x)

    def train_stage_1(
        self,
        train_data: Iterable[tuple[torch.Tensor, torch.Tensor]],
        val_data: Iterable[tuple[torch.Tensor, torch.Tensor]],
        epochs: int,
        lr: float = 1e-3,
    ) -> Dict[str, list[float]]:
        """Train predictor with pure supervised MSE objective."""
        optimizer = optim.Adam(self.predictor.parameters(), lr=lr)
        history = {"train_loss": [], "val_loss": []}
        device = next(self.parameters()).device

        for _ in range(epochs):
            self.predictor.train()
            train_losses: list[float] = []
            for x, y in train_data:
                x, y = x.to(device), y.to(device)
                if x.ndim == 3:
                    x = x.reshape(x.shape[0], -1)
                pred_ret, pred_cov = self.predictor(x)
                true_cov = batch_covariance_target(y)
                loss = prediction_loss(pred_ret, y, pred_cov, true_cov)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            self.predictor.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for x, y in val_data:
                    x, y = x.to(device), y.to(device)
                    if x.ndim == 3:
                        x = x.reshape(x.shape[0], -1)
                    pred_ret, pred_cov = self.predictor(x)
                    true_cov = batch_covariance_target(y)
                    loss = prediction_loss(pred_ret, y, pred_cov, true_cov)
                    val_losses.append(float(loss.item()))

            history["train_loss"].append(float(np.mean(train_losses)) if train_losses else 0.0)
            history["val_loss"].append(float(np.mean(val_losses)) if val_losses else 0.0)

        return history

    def predict_and_optimize(self, historical_returns: torch.Tensor) -> Dict[str, np.ndarray | float]:
        """Run two-stage predict-then-optimize pipeline on one sample batch.

        Args:
            historical_returns: Shape (batch, lookback, n_assets).

        Returns:
            Optimization result dictionary.
        """
        self.predictor.eval()
        with torch.no_grad():
            b, l, n = historical_returns.shape
            x = historical_returns.reshape(b, l * n)
            pred_returns, pred_cov = self.predictor(x)

        mu = pred_returns[0].cpu().numpy()
        cov = pred_cov[0].cpu().numpy()
        result = self.optimizer_layer.optimize_mean_variance(mu, cov)
        return result
