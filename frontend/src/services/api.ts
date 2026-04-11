import axios from "axios";

import {
  BacktestParams,
  BacktestResponse,
  TrainResponse,
  TrainingConfig,
} from "../types";

const API_BASE = "http://localhost:8000/api";

const client = axios.create({
  baseURL: API_BASE,
  timeout: 30000,
});

client.interceptors.response.use(
  (response) => response,
  async (error) => {
    if (!error.config || error.config.__retry) {
      return Promise.reject(error);
    }
    error.config.__retry = true;
    await new Promise((resolve) => setTimeout(resolve, 600));
    return client(error.config);
  },
);

export const apiClient = {
  trainModels: (config: TrainingConfig) => client.post<TrainResponse>("/train", config),

  runBacktest: (modelType: "spo" | "baseline", params: BacktestParams) =>
    client.post<BacktestResponse>("/backtest", { model_type: modelType, ...params }),

  getResults: (jobId: string) => client.get(`/results/${jobId}`),

  getMetrics: () => client.get("/metrics"),

  health: () => client.get<{ status: string }>("/health"),
};
