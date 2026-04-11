import { Link, useLocation } from "react-router-dom";

import { useAppStore } from "../store";

const links = [
  { to: "/", label: "Home" },
  { to: "/analysis", label: "Analysis" },
  { to: "/results", label: "Results" },
];

export default function Navigation() {
  const location = useLocation();
  const theme = useAppStore((s) => s.theme);
  const toggleTheme = useAppStore((s) => s.toggleTheme);

  return (
    <header className={`nav-shell ${theme}`}>
      <div className="brand">
        <h1>SPO Optimizer</h1>
        <p>Decision-Aware Portfolio Learning</p>
      </div>
      <nav>
        {links.map((item) => (
          <Link
            key={item.to}
            to={item.to}
            className={location.pathname === item.to ? "active" : ""}
          >
            {item.label}
          </Link>
        ))}
      </nav>
      <button type="button" onClick={toggleTheme} className="theme-toggle">
        Toggle Theme
      </button>
    </header>
  );
}
