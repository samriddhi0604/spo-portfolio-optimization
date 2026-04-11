import ComparisonTable from "../components/ComparisonTable";
import PortfolioChart from "../components/PortfolioChart";
import { useAppStore } from "../store";

export default function Results() {
  const spo = useAppStore((s) => s.spoBacktest);
  const baseline = useAppStore((s) => s.baselineBacktest);

  return (
    <section className="page shell">
      <h2>Results</h2>
      <PortfolioChart
        dates={spo?.dates ?? []}
        spoValues={spo?.portfolio_values ?? []}
        baselineValues={baseline?.portfolio_values ?? []}
      />
      <ComparisonTable spo={spo?.metrics ?? null} baseline={baseline?.metrics ?? null} />
      <button
        type="button"
        className="action-btn"
        onClick={() => {
          const data = JSON.stringify({ spo, baseline }, null, 2);
          const blob = new Blob([data], { type: "application/json" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "spo-results.json";
          a.click();
          URL.revokeObjectURL(url);
        }}
      >
        Download Results
      </button>
    </section>
  );
}
