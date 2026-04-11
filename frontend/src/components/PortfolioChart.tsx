import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

interface Props {
  dates: string[];
  spoValues: number[];
  baselineValues: number[];
}

export default function PortfolioChart({ dates, spoValues, baselineValues }: Props) {
  const data = dates.map((d, i) => ({
    date: d,
    spo: spoValues[i] ?? null,
    baseline: baselineValues[i] ?? null,
  }));

  return (
    <div className="card chart-card">
      <h3>Portfolio Value: SPO vs Baseline</h3>
      <ResponsiveContainer width="100%" height={320}>
        <LineChart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis dataKey="date" hide />
          <YAxis />
          <Tooltip />
          <Legend />
          <Line type="monotone" dataKey="spo" stroke="#0a7f4f" dot={false} strokeWidth={2} />
          <Line type="monotone" dataKey="baseline" stroke="#cf3c2f" dot={false} strokeWidth={2} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
