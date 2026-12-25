import { useEffect, useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { fetchHealth, fetchMetadata } from "./api";

import Navbar from "./components/Navbar";
import Landing from "./pages/Landing";
import Copilot from "./pages/Copilot";
import Overview from "./pages/Overview";

export default function App() {
  const [health, setHealth] = useState(null);
  const [metadata, setMetadata] = useState(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth(null));
    fetchMetadata().then(setMetadata).catch(() => setMetadata(null));
  }, []);

  return (
    <BrowserRouter>
      <div className="min-h-screen bg-[#09090d] text-slate-100 flex flex-col">
        <Navbar health={health} />
        <main className="flex-1">
          <Routes>
            <Route path="/" element={<Landing metadata={metadata} />} />
            <Route path="/copilot" element={<Copilot />} />
            <Route
              path="/overview"
              element={<Overview health={health} metadata={metadata} />}
            />
          </Routes>
        </main>
        <footer className="border-t border-white/[0.07] py-6 text-center text-[11px] tracking-wide text-[#626274]">
          AeroPulse <span className="mx-2 text-[#343442]">/</span> NASA C-MAPSS FD001
        </footer>
      </div>
    </BrowserRouter>
  );
}