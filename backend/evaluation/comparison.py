"""Comparison utilities for SPO vs baseline model outputs."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


def compare_models(spo_results: Dict, baseline_results: Dict) -> Dict[str, Dict]:
    """Compare model outputs and compute significance on return differences.

    Args:
        spo_results: SPO backtest results.
        baseline_results: Baseline backtest results.

    Returns:
        Dictionary with table-like metric comparisons and significance stats.
    """
    spo_metrics = spo_results.get("metrics", {})
    baseline_metrics = baseline_results.get("metrics", {})

    keys = sorted(set(spo_metrics.keys()).union(set(baseline_metrics.keys())))
    rows = []
    for k in keys:
        s = spo_metrics.get(k, np.nan)
        b = baseline_metrics.get(k, np.nan)
        rows.append({"metric": k, "spo": s, "baseline": b, "delta": s - b})

    table = pd.DataFrame(rows)

    spo_returns = np.asarray(spo_results.get("returns", []), dtype=float)
    baseline_returns = np.asarray(baseline_results.get("returns", []), dtype=float)
    if len(spo_returns) > 2 and len(baseline_returns) > 2:
        _, p_value = ttest_ind(spo_returns, baseline_returns, equal_var=False)
    else:
        p_value = np.nan

    sharpe_improvement = float(spo_metrics.get("sharpe_ratio", 0.0) - baseline_metrics.get("sharpe_ratio", 0.0))
    outperformance_periods = int(np.sum(spo_returns > baseline_returns[: len(spo_returns)])) if len(baseline_returns) else 0

    return {
        "metrics_comparison": table.to_dict(orient="records"),
        "sharpe_improvement": sharpe_improvement,
        "p_value": float(p_value) if not np.isnan(p_value) else np.nan,
        "outperformance_periods": outperformance_periods,
    }
