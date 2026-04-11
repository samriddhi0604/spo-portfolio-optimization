"""Command-line training script for SPO portfolio optimizer."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader as TorchDataLoader
from torch.utils.data import TensorDataset

from config import settings
from data.data_loader import DataLoader
from models.baseline_model import TraditionalPredictor
from models.optimizer import PortfolioOptimizer
from models.predictive_model import ReturnsCovariancePredictor
from models.spo_model import SmartPredictThenOptimize
from training.trainer import SPOTrainer
from utils.helpers import set_seed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training run configuration."""
    parser = argparse.ArgumentParser(description="Train SPO portfolio optimizer")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "yfinance"])
    parser.add_argument("--n_assets", type=int, default=settings.DEFAULT_N_ASSETS)
    parser.add_argument("--epochs", type=int, default=settings.EPOCHS)
    parser.add_argument("--lambda_pred", type=float, default=settings.LAMBDA_PREDICTION)
    parser.add_argument("--lambda_decision", type=float, default=settings.LAMBDA_DECISION)
    parser.add_argument("--output_dir", type=str, default="artifacts")
    return parser.parse_args()


def main() -> None:
    """Execute end-to-end training pipeline."""
    args = parse_args()
    set_seed(settings.SEED)

    loader = DataLoader(seed=settings.SEED)
    if args.dataset == "synthetic":
        loader.load_synthetic(n_assets=args.n_assets, n_days=1800)
    else:
        tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META", "NVDA", "TSLA", "JPM", "XOM", "UNH"][: args.n_assets]
        loader.load_yfinance(tickers=tickers, start_date="2017-01-01", end_date="2024-12-31")

    splits = loader.get_train_val_test_split()
    x_train, y_train = splits["train"]
    x_val, y_val = splits["val"]

    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)

    train_loader = TorchDataLoader(
        TensorDataset(x_train_t, y_train_t),
        batch_size=settings.BATCH_SIZE,
        shuffle=True,
    )
    val_loader = TorchDataLoader(
        TensorDataset(x_val_t, y_val_t),
        batch_size=settings.BATCH_SIZE,
        shuffle=False,
    )

    input_dim = x_train.shape[1] * x_train.shape[2]
    predictor = ReturnsCovariancePredictor(input_dim=input_dim, n_assets=args.n_assets, hidden_dim=settings.HIDDEN_DIM)
    optimizer_layer = PortfolioOptimizer(risk_free_rate=settings.RISK_FREE_RATE, max_weight=settings.MAX_WEIGHT)
    spo = SmartPredictThenOptimize(
        predictor=predictor,
        optimizer=optimizer_layer,
        loss_weights={"prediction": args.lambda_pred, "decision": args.lambda_decision},
    )
    baseline = TraditionalPredictor(input_dim=input_dim, n_assets=args.n_assets, hidden_dim=settings.HIDDEN_DIM)

    trainer = SPOTrainer(
        spo_model=spo,
        baseline_model=baseline,
        config={
            "learning_rate": settings.LEARNING_RATE,
            "weight_decay": settings.WEIGHT_DECAY,
            "patience": settings.EARLY_STOPPING_PATIENCE,
        },
    )
    history = trainer.train(train_loader=train_loader, val_loader=val_loader, epochs=args.epochs)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(str(out_dir / "spo_checkpoint.pt"))
    trainer.save_history_json(str(out_dir / "training_history.json"))
    print({"status": "ok", "history_keys": list(history.keys())})


if __name__ == "__main__":
    main()
