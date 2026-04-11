import Dashboard from "../components/Dashboard";
import { useAppStore } from "../store";

export default function Analysis() {
  const history = useAppStore((s) => s.trainingHistory);

  return (
    <section className="page">
      <Dashboard />
      <div className="card shell">
        <h3>Training History</h3>
        <pre>{JSON.stringify(history, null, 2)}</pre>
      </div>
    </section>
  );
}
