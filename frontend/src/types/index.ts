export interface PortfolioWeights {
  asset_names: string[];
  weights: number[];
  return: number;
  volatility: number;
  sharpe_ratio: number;
}

export interface MetricsResult {
  sharpe_ratio: number;
  sortino_ratio: number;
  max_drawdown: number;
  cvar_95: number;
  annual_return: number;
  annual_volatility?: number;
  calmar_ratio?: number;
  win_rate?: number;
}

export interface BacktestResult {
  dates: string[];
  portfolio_values: number[];
  weights_history: number[][];
  returns: number[];
  drawdown: number[];
  metrics: MetricsResult;
}

export interface TrainingConfig {
  dataset: "synthetic" | "yfinance";
  n_assets: number;
  epochs: number;
  lambda_pred: number;
  lambda_decision: number;
}

export interface BacktestParams {
  train_window: number;
  test_window: number;
  rebalance_freq: "daily" | "weekly" | "biweekly" | "monthly";
}

export interface ComparisonMetrics {
  spo_metrics: MetricsResult;
  baseline_metrics: MetricsResult;
  sharpe_improvement: number;
  outperformance_days: number;
}

export interface TrainResponse {
  job_id: string;
  history: Record<string, number[]>;
}

export interface BacktestResponse {
  job_id: string;
  results: BacktestResult;
}
