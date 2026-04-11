interface Props {
  label: string;
  value: number;
  hint?: string;
}

export default function MetricsCard({ label, value, hint }: Props) {
  const positive = value >= 0;
  return (
    <div className="metric-card">
      <h4>{label}</h4>
      <p className={positive ? "metric-pos" : "metric-neg"}>{value.toFixed(4)}</p>
      {hint && <small>{hint}</small>}
    </div>
  );
}
