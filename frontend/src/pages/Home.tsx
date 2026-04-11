import { Link } from "react-router-dom";

export default function Home() {
  return (
    <section className="page shell">
      <h2>Smart Predict-then-Optimize Portfolio Lab</h2>
      <p>
        Explore end-to-end decision-aware learning where models optimize portfolio outcomes directly,
        not only prediction error.
      </p>
      <div className="hero-actions">
        <Link className="hero-btn" to="/analysis">
          Get Started
        </Link>
        <Link className="hero-btn muted" to="/results">
          View Results
        </Link>
      </div>
    </section>
  );
}
