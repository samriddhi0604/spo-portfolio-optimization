import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { BacktestResult } from "../types";

interface Props {
  title: string;
  result: BacktestResult | null;
}

export default function BacktestResults({ title, result }: Props) {
  if (!result) {
    return <div className="card">No backtest output yet for {title}.</div>;
  }

  const data = result.dates.map((date, i) => ({
    date,
    value: result.portfolio_values[i] ?? 0,
    drawdown: result.drawdown[i] ?? 0,
    ret: result.returns[i] ?? 0,
  }));

  return (
    <section className="card">
      <h3>{title}</h3>

      <div className="mini-grid">
        <div>
          <h4>Cumulative Value</h4>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="date" hide />
              <YAxis />
              <Tooltip />
              <Area type="monotone" dataKey="value" stroke="#2267b3" fill="#87b8ea" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div>
          <h4>Drawdown</h4>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="date" hide />
              <YAxis />
              <Tooltip />
              <Bar dataKey="drawdown" fill="#cf3c2f" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div>
          <h4>Rolling Return Proxy</h4>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="date" hide />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="ret" stroke="#0a7f4f" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
