# SPO Portfolio Optimizer

A full-stack Smart Predict-then-Optimize (SPO) portfolio optimization application that compares:

- End-to-end decision-aware learning (SPO)
- Traditional two-stage prediction-then-optimization baseline

The project includes a FastAPI backend, PyTorch/cvxpy model stack, and a React TypeScript dashboard for training, backtesting, and comparing results.

**Live demo:** https://samriddhi0604.github.io/spo-portfolio-optimization/ (a static results page: no server, nothing is trained in your browser).

The demo shows one precomputed run on **synthetic data**, produced by `scripts/export_demo_results.py` with this repo's own training and backtest code. It reports the unseen-data slice separately from the whole backtest, because the first 80% of the timeline overlaps the training and validation data. In the committed run, the baseline did slightly better than SPO on unseen data (not statistically significant), so the demo is a demonstration of the method, not a claim that SPO wins. To regenerate: `cd backend && PYTHONPATH=. python ../scripts/export_demo_results.py 25`.

---

## 1. What This Project Does

This application is designed to show why optimizing for downstream decisions can outperform optimizing only prediction error.

Core flow:

1. Load market/synthetic data
2. Train SPO and baseline models
3. Generate portfolio allocations
4. Run walk-forward backtests
5. Compare risk/return metrics in the UI

Key outputs:

- Portfolio weights
- Portfolio value time series
- Sharpe/Sortino/Drawdown/CVaR metrics
- SPO vs baseline comparison

---

## 2. Tech Stack

### Backend

- FastAPI
- PyTorch
- cvxpy
- pandas, numpy, scipy, scikit-learn
- yfinance (optional, for real market data)

### Frontend

- React + TypeScript
- Vite
- Recharts
- Zustand
- Axios

---

## 3. Repository Structure

```text
spo-portfolio-optimizer/
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── routes/
│   ├── utils/
│   └── tests/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── types/
│   │   ├── styles/
│   │   └── App.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 4. Prerequisites

For local runs:

- Python 3.14+ (or 3.13+)
- Node.js 20+
- npm 10+

For containerized runs:

- Docker Desktop (or Docker Engine + Compose)

---

## 5. Running the Project (Local)

## 5.1 Backend Setup

From project root:

```bash
cd backend
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Backend will be available at:

- API base: `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/api/health`

## 5.2 Frontend Setup

Open a second terminal:

```bash
cd frontend
npm install
npx vite --host 127.0.0.1 --port 3000 --strictPort
```

Frontend UI will be available at:

- `http://127.0.0.1:3000`

Note: `npm run dev -- --host ... --port ...` can be shell-specific. The explicit `npx vite ...` command above is the most reliable.

---

## 6. Running with Docker

From project root:

```bash
docker compose up --build
```

Services:

- Backend: `http://localhost:8000`
- Frontend: `http://localhost:3000`

Stop services:

```bash
docker compose down
```

---

## 7. How to Use the Application

Once both backend and frontend are running:

1. Open `http://127.0.0.1:3000`
2. Go to **Analysis**
3. In the configuration form, set:
	 - Dataset (`synthetic` recommended first)
	 - Number of assets
	 - Epochs
	 - Loss weights (`lambda_pred`, `lambda_decision`)
4. Click **Train Models**
5. After training completes, click **Run Backtests**
6. Review results in dashboard cards/charts/table
7. Go to **Results** page for summary and use **Download Results**

Recommended first test run:

- Dataset: `synthetic`
- Assets: `5`
- Epochs: `1` to `5`
- Lambda prediction: `0.5`
- Lambda decision: `0.5`

---

## 8. API Endpoints

Base URL: `http://127.0.0.1:8000/api`

### `GET /health`

Check service liveness.

### `POST /train`

Train SPO and baseline models.

Example payload:

```json
{
	"dataset": "synthetic",
	"n_assets": 5,
	"epochs": 1,
	"lambda_pred": 0.5,
	"lambda_decision": 0.5
}
```

### `POST /predict`

Predict portfolio weights from historical return window.

### `POST /backtest`

Run walk-forward backtest.

Example payload:

```json
{
	"model_type": "spo",
	"train_window": 252,
	"test_window": 21,
	"rebalance_freq": "weekly"
}
```

`model_type` supports `spo` and `baseline`.

### `GET /results/{job_id}`

Retrieve cached training/backtest result by job id.

### `GET /metrics`

Retrieve cached latest training metrics history.

---

## 9. CLI Training (Backend Only)

You can run training without the frontend:

```bash
cd backend
python -m training.train --dataset synthetic --n_assets 10 --epochs 20 --lambda_pred 0.5 --lambda_decision 0.5
```

Artifacts are written to:

- `artifacts/spo_checkpoint.pt`
- `artifacts/training_history.json`

---

## 10. Testing

Backend tests:

```bash
cd backend
python -m pytest -q
```

Current test coverage includes:

- Data utilities
- Optimizer invariants
- API health route
- Integration smoke (train + backtest)

---

## 11. Troubleshooting

### Frontend starts on wrong port

Use:

```bash
npx vite --host 127.0.0.1 --port 3000 --strictPort
```

### Backend tests fail with `httpx` missing

Install requirements again in the same Python environment used to run tests:

```bash
python -m pip install -r backend/requirements.txt
```

### Environment mismatch (venv vs system Python)

If you activate a virtual environment, install backend dependencies inside that environment before running backend/test commands.

### Yahoo Finance issues

If internet/rate-limited, switch to `synthetic` dataset for stable local demo runs.

---

## 12. Implementation Notes

- SPO training uses a differentiable softmax allocation approximation to keep end-to-end gradients stable.
- Classical convex optimization routines are implemented in `models/optimizer.py` for analysis and baseline workflows.
- The baseline is trained on prediction error only (two-stage), using the same network and data as SPO, so the comparison is against a trained model.
- Backtesting is rolling: at each rebalance the model sees only the previous `train_window` days. Weights are held for `min(rebalance step, test_window)` days, so every day is counted once. A transaction cost proportional to turnover is charged after each rebalance (`TRANSACTION_COST`).

### Known limitations

- Models are trained once, not retrained at each step, so this is a rolling evaluation, not a strict walk-forward with retraining.
- The backtest runs over the full dataset, including the period the models were trained on. Treat the numbers as a demo, not out-of-sample evidence.
- Both SPO and the baseline turn predicted returns into weights with a softmax. The cvxpy optimizer in `models/optimizer.py` is not used in the backtest path.
- `train_window` must equal the lookback the model was built with (252), because the network input size is fixed.

---

## 13. Future Improvements

- Add persistent job/result storage (PostgreSQL/Redis)
- Add websocket training progress streaming in UI
- Expand statistical significance reporting in model comparison
- Add stronger frontend E2E tests and API contract tests

