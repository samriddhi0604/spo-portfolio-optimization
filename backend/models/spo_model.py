"""Smart Predict-then-Optimize framework."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from models.optimizer import PortfolioOptimizer
from models.predictive_model import ReturnsCovariancePredictor
from training.loss_functions import decision_loss, prediction_loss, spo_loss


@dataclass
class SPOLossWeights:
    """Loss component weights for SPO training."""

    prediction: float = 0.5
    decision: float = 0.5


class SmartPredictThenOptimize(nn.Module):
    """End-to-end SPO model with differentiable approximation of allocation."""

    def __init__(
        self,
        predictor: ReturnsCovariancePredictor,
        optimizer: PortfolioOptimizer,
        loss_weights: Dict[str, float] | None = None,
    ):
        """Initialize SPO module.

        Args:
            predictor: Predictive return/covariance network.
            optimizer: Portfolio optimizer used for non-differentiable evaluation paths.
            loss_weights: Optional dictionary for prediction and decision weights.
        """
        super().__init__()
        self.predictor = predictor
        self.optimizer = optimizer
        self.loss_weights = SPOLossWeights(
            prediction=(loss_weights or {}).get("prediction", 0.5),
            decision=(loss_weights or {}).get("decision", 0.5),
        )

    def _softmax_allocator(self, predicted_returns: torch.Tensor) -> torch.Tensor:
        """Differentiable long-only allocator for end-to-end training.

        This layer approximates optimization behavior while remaining fully differentiable.
        """
        return torch.softmax(predicted_returns, dim=-1)

    def forward(self, historical_returns: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run SPO forward pass and produce portfolio outputs.

        Args:
            historical_returns: Tensor shape (batch, lookback, n_assets).

        Returns:
            Dictionary of predictions, weights, and portfolio statistics.
        """
        b, lookback, n_assets = historical_returns.shape
        x = historical_returns.reshape(b, lookback * n_assets)
        predicted_returns, predicted_cov = self.predictor(x)

        optimal_weights = self._softmax_allocator(predicted_returns)
        portfolio_return = torch.sum(optimal_weights * predicted_returns, dim=-1)

        cov_w = torch.bmm(predicted_cov, optimal_weights.unsqueeze(-1)).squeeze(-1)
        portfolio_variance = torch.sum(optimal_weights * cov_w, dim=-1)
        portfolio_volatility = torch.sqrt(torch.clamp(portfolio_variance, min=1e-8))
        sharpe_ratio = portfolio_return / (portfolio_volatility + 1e-8)

        return {
            "predicted_returns": predicted_returns,
            "predicted_cov": predicted_cov,
            "optimal_weights": optimal_weights,
            "portfolio_return": portfolio_return,
            "portfolio_volatility": portfolio_volatility,
            "sharpe_ratio": sharpe_ratio,
        }

    def compute_spo_loss(
        self,
        historical_returns: torch.Tensor,
        future_returns: torch.Tensor,
        true_cov: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute integrated SPO objective.

        Args:
            historical_returns: Input historical windows.
            future_returns: Next-period realized returns.
            true_cov: Optional realized covariance target.

        Returns:
            Weighted scalar SPO loss.
        """
        outputs = self.forward(historical_returns)
        pred_ret = outputs["predicted_returns"]
        pred_cov = outputs["predicted_cov"]
        weights = outputs["optimal_weights"]

        if true_cov is None:
            cov_np = np.cov(future_returns.detach().cpu().numpy().T)
            cov_np = np.asarray(cov_np, dtype=np.float32)
            true_cov = torch.from_numpy(cov_np).to(future_returns.device)
            true_cov = true_cov.unsqueeze(0).repeat(future_returns.shape[0], 1, 1)

        pred_loss = prediction_loss(pred_ret, future_returns, pred_cov, true_cov)
        dec_loss = decision_loss(weights, future_returns)
        return spo_loss(
            pred_loss,
            dec_loss,
            lambda_pred=self.loss_weights.prediction,
            lambda_decision=self.loss_weights.decision,
        )
