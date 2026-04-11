import { MetricsResult } from "../types";

interface Props {
  spo: MetricsResult | null;
  baseline: MetricsResult | null;
}

const metricRows: Array<keyof MetricsResult> = [
  "sharpe_ratio",
  "annual_return",
  "annual_volatility",
  "max_drawdown",
  "cvar_95",
  "calmar_ratio",
  "sortino_ratio",
];

export default function ComparisonTable({ spo, baseline }: Props) {
  if (!spo || !baseline) {
    return <div className="card">Run both backtests to compare metrics.</div>;
  }

  return (
    <div className="card">
      <h3>Metrics Comparison</h3>
      <table className="comparison-table">
        <thead>
          <tr>
            <th>Metric</th>
            <th>SPO</th>
            <th>Baseline</th>
            <th>Delta</th>
          </tr>
        </thead>
        <tbody>
          {metricRows.map((key) => {
            const s = spo[key] ?? 0;
            const b = baseline[key] ?? 0;
            const delta = s - b;
            return (
              <tr key={key}>
                <td>{key}</td>
                <td>{s.toFixed(4)}</td>
                <td>{b.toFixed(4)}</td>
                <td className={delta >= 0 ? "pos" : "neg"}>{delta.toFixed(4)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
