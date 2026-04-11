import { FormEvent, useState } from "react";

import { useAppStore } from "../store";
import { TrainingConfig } from "../types";

interface Props {
  onSubmit: (config: TrainingConfig) => Promise<void>;
}

export default function ConfigForm({ onSubmit }: Props) {
  const storeConfig = useAppStore((s) => s.trainingConfig);
  const setConfig = useAppStore((s) => s.setTrainingConfig);
  const loading = useAppStore((s) => s.loading);

  const [local, setLocal] = useState<TrainingConfig>(storeConfig);
  const [error, setError] = useState<string>("");

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (local.lambda_pred + local.lambda_decision <= 0) {
      setError("Loss weights must have positive total weight.");
      return;
    }
    setError("");
    setConfig(local);
    await onSubmit(local);
  };

  return (
    <form className="config-form" onSubmit={handleSubmit}>
      <h3>Model Configuration</h3>

      <label>
        Dataset
        <select
          value={local.dataset}
          onChange={(e) => setLocal({ ...local, dataset: e.target.value as TrainingConfig["dataset"] })}
        >
          <option value="synthetic">Synthetic</option>
          <option value="yfinance">Yahoo Finance</option>
        </select>
      </label>

      <label>
        Number of Assets
        <input
          type="number"
          min={2}
          max={50}
          value={local.n_assets}
          onChange={(e) => setLocal({ ...local, n_assets: Number(e.target.value) })}
        />
      </label>

      <label>
        Epochs
        <input
          type="number"
          min={1}
          max={500}
          value={local.epochs}
          onChange={(e) => setLocal({ ...local, epochs: Number(e.target.value) })}
        />
      </label>

      <label>
        Lambda Prediction
        <input
          type="number"
          step="0.1"
          min={0}
          max={1}
          value={local.lambda_pred}
          onChange={(e) => setLocal({ ...local, lambda_pred: Number(e.target.value) })}
        />
      </label>

      <label>
        Lambda Decision
        <input
          type="number"
          step="0.1"
          min={0}
          max={1}
          value={local.lambda_decision}
          onChange={(e) => setLocal({ ...local, lambda_decision: Number(e.target.value) })}
        />
      </label>

      {error && <p className="form-error">{error}</p>}
      <button type="submit" disabled={loading}>
        {loading ? "Training..." : "Train Models"}
      </button>
    </form>
  );
}
