import BacktestResults from "./BacktestResults";
import ComparisonTable from "./ComparisonTable";
import ConfigForm from "./ConfigForm";
import MetricsCard from "./MetricsCard";
import PortfolioChart from "./PortfolioChart";
import { apiClient } from "../services/api";
import { useAppStore } from "../store";
import { BacktestParams, TrainingConfig } from "../types";

export default function Dashboard() {
  const loading = useAppStore((s) => s.loading);
  const setLoading = useAppStore((s) => s.setLoading);
  const setHistory = useAppStore((s) => s.setTrainingHistory);
  const setSpoBacktest = useAppStore((s) => s.setSpoBacktest);
  const setBaselineBacktest = useAppStore((s) => s.setBaselineBacktest);
  const spoBacktest = useAppStore((s) => s.spoBacktest);
  const baselineBacktest = useAppStore((s) => s.baselineBacktest);

  const runTrain = async (cfg: TrainingConfig) => {
    setLoading(true);
    try {
      const response = await apiClient.trainModels(cfg);
      setHistory(response.data.history);
    } finally {
      setLoading(false);
    }
  };

  const params: BacktestParams = {
    train_window: 252,
    test_window: 21,
    rebalance_freq: "weekly",
  };

  const runBacktests = async () => {
    setLoading(true);
    try {
      const [spo, baseline] = await Promise.all([
        apiClient.runBacktest("spo", params),
        apiClient.runBacktest("baseline", params),
      ]);
      setSpoBacktest(spo.data.results);
      setBaselineBacktest(baseline.data.results);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="dashboard-grid">
      <aside className="left-panel">
        <ConfigForm onSubmit={runTrain} />
        <button type="button" className="action-btn" onClick={runBacktests} disabled={loading}>
          {loading ? "Running..." : "Run Backtests"}
        </button>
      </aside>

      <section className="center-panel">
        <PortfolioChart
          dates={spoBacktest?.dates ?? []}
          spoValues={spoBacktest?.portfolio_values ?? []}
          baselineValues={baselineBacktest?.portfolio_values ?? []}
        />
        <BacktestResults title="SPO Backtest" result={spoBacktest} />
        <BacktestResults title="Baseline Backtest" result={baselineBacktest} />
      </section>

      <aside className="right-panel">
        <MetricsCard
          label="SPO Sharpe"
          value={spoBacktest?.metrics?.sharpe_ratio ?? 0}
          hint="Higher is better"
        />
        <MetricsCard
          label="Baseline Sharpe"
          value={baselineBacktest?.metrics?.sharpe_ratio ?? 0}
          hint="Reference strategy"
        />
        <MetricsCard
          label="Sharpe Delta"
          value={(spoBacktest?.metrics?.sharpe_ratio ?? 0) - (baselineBacktest?.metrics?.sharpe_ratio ?? 0)}
        />
        <ComparisonTable spo={spoBacktest?.metrics ?? null} baseline={baselineBacktest?.metrics ?? null} />
      </aside>
    </main>
  );
}
