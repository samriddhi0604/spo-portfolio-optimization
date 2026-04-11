import { BrowserRouter as Router, Route, Routes } from "react-router-dom";

import Navigation from "./components/Navigation";
import Analysis from "./pages/Analysis";
import Home from "./pages/Home";
import Results from "./pages/Results";
import { useAppStore } from "./store";

export default function App() {
  const theme = useAppStore((s) => s.theme);
  return (
    <div className={`app ${theme}`}>
      <Router>
        <Navigation />
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/analysis" element={<Analysis />} />
          <Route path="/results" element={<Results />} />
        </Routes>
      </Router>
    </div>
  );
}
