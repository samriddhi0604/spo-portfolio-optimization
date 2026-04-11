import { create } from "zustand";

import { BacktestResult, TrainingConfig } from "./types";

interface AppState {
  trainingConfig: TrainingConfig;
  trainingHistory: Record<string, number[]> | null;
  spoBacktest: BacktestResult | null;
  baselineBacktest: BacktestResult | null;
  loading: boolean;
  theme: "light" | "dark";
  setTrainingConfig: (cfg: TrainingConfig) => void;
  setTrainingHistory: (history: Record<string, number[]>) => void;
  setSpoBacktest: (result: BacktestResult) => void;
  setBaselineBacktest: (result: BacktestResult) => void;
  setLoading: (loading: boolean) => void;
  toggleTheme: () => void;
}

export const useAppStore = create<AppState>((set) => ({
  trainingConfig: {
    dataset: "synthetic",
    n_assets: 10,
    epochs: 20,
    lambda_pred: 0.5,
    lambda_decision: 0.5,
  },
  trainingHistory: null,
  spoBacktest: null,
  baselineBacktest: null,
  loading: false,
  theme: "light",
  setTrainingConfig: (cfg) => set({ trainingConfig: cfg }),
  setTrainingHistory: (history) => set({ trainingHistory: history }),
  setSpoBacktest: (result) => set({ spoBacktest: result }),
  setBaselineBacktest: (result) => set({ baselineBacktest: result }),
  setLoading: (loading) => set({ loading }),
  toggleTheme: () => set((state) => ({ theme: state.theme === "light" ? "dark" : "light" })),
}));
