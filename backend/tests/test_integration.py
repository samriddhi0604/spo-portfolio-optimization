"""Integration smoke test for the training and backtesting flow."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def test_train_then_backtest_flow() -> None:
    train_payload = {
        "dataset": "synthetic",
        "n_assets": 5,
        "epochs": 1,
        "lambda_pred": 0.5,
        "lambda_decision": 0.5,
    }
    train_response = client.post("/api/train", json=train_payload)
    assert train_response.status_code == 200

    backtest_payload = {
        "model_type": "spo",
        "train_window": 252,
        "test_window": 21,
        "rebalance_freq": "weekly",
    }
    backtest_response = client.post("/api/backtest", json=backtest_payload)
    assert backtest_response.status_code == 200
    assert "results" in backtest_response.json()

    baseline_payload = {
        "model_type": "baseline",
        "train_window": 252,
        "test_window": 21,
        "rebalance_freq": "weekly",
    }
    baseline_response = client.post("/api/backtest", json=baseline_payload)
    assert baseline_response.status_code == 200
    assert "results" in baseline_response.json()
