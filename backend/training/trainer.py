"""Training orchestration for SPO and baseline models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.optim as optim

from models.baseline_model import TraditionalPredictor
from models.spo_model import SmartPredictThenOptimize
from training.callbacks import EarlyStopping


class SPOTrainer:
    """Manage end-to-end training loops, validation, and checkpoints."""

    def __init__(
        self,
        spo_model: SmartPredictThenOptimize,
        baseline_model: TraditionalPredictor,
        config: Dict,
    ):
        """Initialize trainer with both SPO and baseline models."""
        self.spo_model = spo_model
        self.baseline_model = baseline_model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.spo_model.to(self.device)
        self.baseline_model.to(self.device)

        self.optimizer = optim.Adam(
            self.spo_model.parameters(),
            lr=config.get("learning_rate", 1e-3),
            weight_decay=config.get("weight_decay", 1e-4),
        )
        self.early_stopping = EarlyStopping(patience=config.get("patience", 10))
        self.history = {
            "spo_loss": [],
            "baseline_loss": [],
            "spo_sharpe": [],
            "val_sharpe": [],
        }

    def train(self, train_loader, val_loader, epochs: int) -> Dict[str, List[float]]:
        """Train SPO model and track baseline metrics.

        Args:
            train_loader: Training dataloader yielding (X, y).
            val_loader: Validation dataloader yielding (X, y).
            epochs: Number of epochs.

        Returns:
            Training history dictionary.
        """
        # The baseline is the classic two-stage approach: train the predictor on
        # prediction error only, then allocate from its forecasts. Train it here so
        # the comparison against SPO is against a trained model, not random weights.
        baseline_history = self.baseline_model.train_stage_1(
            train_loader,
            val_loader,
            epochs=epochs,
            lr=self.config.get("learning_rate", 1e-3),
        )
        baseline_train_loss = baseline_history.get("train_loss", [])

        for epoch in range(epochs):
            self.spo_model.train()
            epoch_losses: list[float] = []
            epoch_sharpes: list[float] = []

            for x_hist, y_future in train_loader:
                x_hist = x_hist.to(self.device)
                y_future = y_future.to(self.device)
                loss = self.spo_model.compute_spo_loss(x_hist, y_future)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_losses.append(float(loss.item()))
                with torch.no_grad():
                    out = self.spo_model(x_hist)
                    epoch_sharpes.append(float(torch.mean(out["sharpe_ratio"]).item()))

            val_metrics = self.validate(val_loader)
            self.history["spo_loss"].append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)
            self.history["spo_sharpe"].append(float(np.mean(epoch_sharpes)) if epoch_sharpes else 0.0)
            self.history["val_sharpe"].append(val_metrics["sharpe"])
            self.history["baseline_loss"].append(
                baseline_train_loss[epoch] if epoch < len(baseline_train_loss) else 0.0
            )

            if self.early_stopping.step(val_metrics["sharpe"]):
                break

        return self.history

    def validate(self, val_loader) -> Dict[str, float]:
        """Evaluate validation Sharpe and return.

        Args:
            val_loader: Validation dataloader.

        Returns:
            Validation metrics dictionary.
        """
        self.spo_model.eval()
        sharpes: list[float] = []
        returns: list[float] = []
        with torch.no_grad():
            for x_hist, _ in val_loader:
                x_hist = x_hist.to(self.device)
                out = self.spo_model(x_hist)
                sharpes.append(float(torch.mean(out["sharpe_ratio"]).item()))
                returns.append(float(torch.mean(out["portfolio_return"]).item()))

        return {
            "sharpe": float(np.mean(sharpes)) if sharpes else 0.0,
            "portfolio_return": float(np.mean(returns)) if returns else 0.0,
        }

    def save_checkpoint(self, path: str) -> None:
        """Save model and training state to disk."""
        checkpoint = {
            "spo_state_dict": self.spo_model.state_dict(),
            "history": self.history,
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str) -> None:
        """Load model and training state from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.spo_model.load_state_dict(checkpoint["spo_state_dict"])
        self.history = checkpoint.get("history", self.history)

    def save_history_json(self, path: str) -> None:
        """Persist training history for frontend visualization."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
