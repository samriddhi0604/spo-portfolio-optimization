"""PyTorch model to predict expected returns and covariance parameters."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ReturnsCovariancePredictor(nn.Module):
    """Neural predictor with separate heads for returns and covariance."""

    def __init__(self, input_dim: int, n_assets: int, hidden_dim: int = 256, dropout: float = 0.3):
        """Initialize predictor network.

        Args:
            input_dim: Flattened feature size.
            n_assets: Number of assets.
            hidden_dim: Hidden layer width.
            dropout: Dropout probability.
        """
        super().__init__()
        self.n_assets = n_assets
        self.cov_params_dim = n_assets * (n_assets + 1) // 2

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        self.returns_head = nn.Linear(hidden_dim // 2, n_assets)
        self.cov_head = nn.Linear(hidden_dim // 2, self.cov_params_dim)

    def _build_psd_covariance(self, cov_params: torch.Tensor) -> torch.Tensor:
        """Convert packed lower-triangular params into PSD covariance matrix."""
        b = cov_params.shape[0]
        device = cov_params.device
        l = torch.zeros((b, self.n_assets, self.n_assets), device=device)
        tril_idx = torch.tril_indices(row=self.n_assets, col=self.n_assets, offset=0, device=device)
        l[:, tril_idx[0], tril_idx[1]] = cov_params

        diag = torch.diagonal(l, dim1=-2, dim2=-1)
        safe_diag = torch.nn.functional.softplus(diag) + 1e-4
        l = l.clone()
        l[:, torch.arange(self.n_assets), torch.arange(self.n_assets)] = safe_diag

        cov = torch.bmm(l, l.transpose(1, 2))
        eye = torch.eye(self.n_assets, device=device).unsqueeze(0).expand(b, -1, -1)
        return cov + 1e-6 * eye

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict expected returns and PSD covariance matrix.

        Args:
            x: Input tensor shape (batch, input_dim).

        Returns:
            Tuple of predicted returns (batch, n_assets) and covariance (batch, n_assets, n_assets).
        """
        h = self.backbone(x)
        pred_returns = self.returns_head(h)
        cov_params = self.cov_head(h)
        pred_cov = self._build_psd_covariance(cov_params)
        return pred_returns, pred_cov

    def predict_psd_covariance(self, x: torch.Tensor) -> torch.Tensor:
        """Predict a positive semi-definite covariance matrix from input features."""
        _, cov = self.forward(x)
        return cov
