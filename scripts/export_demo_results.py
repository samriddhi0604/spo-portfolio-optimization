"""Train both models with the project's own code and export results for the static demo page.

Run from the repo root:   cd backend && PYTHONPATH=. python ../scripts/export_demo_results.py
Writes demo/results.json. Everything in that file comes from this run: nothing is typed by hand.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from config import settings
from data.data_loader import DataLoader
from evaluation.backtest import Backtester
from evaluation.comparison import compare_models
from models.baseline_model import TraditionalPredictor
from models.optimizer import PortfolioOptimizer
from models.predictive_model import ReturnsCovariancePredictor
from models.spo_model import SmartPredictThenOptimize
from training.trainer import SPOTrainer

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 25
N_ASSETS = 10
LOOKBACK = 252

torch.manual_seed(settings.SEED)
np.random.seed(settings.SEED)

loader = DataLoader(seed=settings.SEED)
df = loader.load_synthetic(n_assets=N_ASSETS, n_days=1800)
splits = loader.get_train_val_test_split()
n_windows = sum(len(v[0]) for v in splits.values())
n_train, n_val = len(splits["train"][0]), len(splits["val"][0])
rets = df.pct_change().dropna()
index = loader.returns_df.index

def dl(key, shuffle):
    x, y = splits[key]
    ds = torch.utils.data.TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return torch.utils.data.DataLoader(ds, batch_size=settings.BATCH_SIZE, shuffle=shuffle)

input_dim = LOOKBACK * N_ASSETS
predictor = ReturnsCovariancePredictor(input_dim=input_dim, n_assets=N_ASSETS, hidden_dim=settings.HIDDEN_DIM)
optimizer = PortfolioOptimizer(risk_free_rate=settings.RISK_FREE_RATE, max_weight=settings.MAX_WEIGHT)
spo = SmartPredictThenOptimize(predictor=predictor, optimizer=optimizer)
baseline = TraditionalPredictor(input_dim=input_dim, n_assets=N_ASSETS, hidden_dim=settings.HIDDEN_DIM)

trainer = SPOTrainer(spo_model=spo, baseline_model=baseline, config={
    "learning_rate": settings.LEARNING_RATE, "weight_decay": settings.WEIGHT_DECAY, "patience": settings.EARLY_STOPPING_PATIENCE})
history = trainer.train(dl("train", True), dl("val", False), epochs=EPOCHS)
print("epochs run:", len(history["spo_loss"]))

def backtest(model):
    bt = Backtester(model=model, data=rets, transaction_cost=settings.TRANSACTION_COST)
    return bt.run_walkforward(train_window=252, test_window=21, rebalance_freq="weekly")

res = {"spo": backtest(spo), "baseline": backtest(baseline)}
comp = compare_models(res["spo"], res["baseline"])

def clean(v):
    if isinstance(v, (np.floating, float)):
        return None if (math.isnan(v) or math.isinf(v)) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v

def pack(r):
    return {
        "values": [round(float(x), 5) for x in r["portfolio_values"]],
        "drawdown": [round(float(x), 5) for x in r["drawdown"]],
        "metrics": clean(r["metrics"]),
        "weights": np.round(np.asarray(r["weights_history"]), 4).tolist(),
    }

from evaluation.metrics import PortfolioMetrics
from scipy.stats import ttest_ind

dates = [d.date().isoformat() for d in res["spo"]["dates"]]
# Both models are trained on the first 60% of windows and validated on the next 20%.
# Only the last 20% is data they never saw. Report that slice separately and honestly.
val_end = index[LOOKBACK + n_train + n_val].date().isoformat()
j = next(i for i, d in enumerate(dates) if d >= val_end)  # first test date
pm = PortfolioMetrics()
def test_block(r):
    ret = np.asarray(r["returns"])[j - 1:]
    vals = np.asarray(r["portfolio_values"])[j - 1:]
    vals = vals / vals[0] * 100000.0
    peak = np.maximum.accumulate(vals)
    return {"returns": ret, "values": [round(float(x), 3) for x in vals],
            "drawdown": [round(float((v - p) / p), 5) for v, p in zip(vals, peak)],
            "metrics": clean(pm.compute_all_metrics(ret))}
tb = {k: test_block(res[k]) for k in res}
_, p_test = ttest_ind(tb["spo"]["returns"], tb["baseline"]["returns"], equal_var=False)
test = {
    "start_index": j, "start_date": dates[j - 1], "end_date": dates[-1], "n_days": len(tb["spo"]["returns"]),
    "spo": {k: v for k, v in tb["spo"].items() if k != "returns"},
    "baseline": {k: v for k, v in tb["baseline"].items() if k != "returns"},
    "p_value": clean(float(p_test)),
    "days_spo_better": int(np.sum(tb["spo"]["returns"] > tb["baseline"]["returns"])),
}
out = {
    "about": "Produced by scripts/export_demo_results.py using this repo's own training and backtest code, on synthetic data.",
    "settings": {
        "n_assets": N_ASSETS, "lookback": LOOKBACK, "epochs_requested": EPOCHS, "epochs_run": len(history["spo_loss"]),
        "lambda_pred": settings.LAMBDA_PREDICTION, "lambda_decision": settings.LAMBDA_DECISION, "hidden_dim": settings.HIDDEN_DIM,
        "max_weight": settings.MAX_WEIGHT, "risk_free_rate": settings.RISK_FREE_RATE, "transaction_cost": settings.TRANSACTION_COST,
        "rebalance": "weekly", "seed": settings.SEED, "split": "60/20/20",
    },
    "assets": list(df.columns),
    "dates": dates,
    "train_end_date": index[LOOKBACK + n_train].date().isoformat(),
    "val_end_date": index[LOOKBACK + n_train + n_val].date().isoformat(),
    "history": clean(history),
    "spo": pack(res["spo"]),
    "baseline": pack(res["baseline"]),
    "comparison": clean(comp),
    "test": test,
}
Path("../demo").mkdir(exist_ok=True)
Path("../demo/results.json").write_text(json.dumps(out, separators=(",", ":")))
print("dates", len(dates), "train_end", out["train_end_date"], "val_end", out["val_end_date"])
print("TEST spo", test["spo"]["metrics"]); print("TEST base", test["baseline"]["metrics"]); print("test", test["start_date"], test["end_date"], test["n_days"], test["p_value"], test["days_spo_better"])
print("spo", out["spo"]["metrics"]); print("baseline", out["baseline"]["metrics"]); print("cmp", out["comparison"]["sharpe_improvement"], out["comparison"]["p_value"])
