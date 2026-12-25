import { useEffect, useState } from "react";

const API_BASE = "http://127.0.0.1:8000";

const SENSOR_OPTIONS = [
  "s2_roll_mean",
  "s3_roll_mean",
  "s4_roll_mean",
  "s9_roll_mean",
  "s11_roll_mean",
  "s15_roll_mean",
];

const STATUS_STYLES = {
  CRITICAL: "bg-red-500/15 text-red-400 border-red-500/40",
  WARNING: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  NORMAL: "bg-emerald-500/15 text-emerald-400 border-emerald-500/40",
};

export default function App() {
  const [health, setHealth] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [predictedRul, setPredictedRul] = useState(8.4);
  const [selectedSensors, setSelectedSensors] = useState(["s3_roll_mean", "s2_roll_mean", "s9_roll_mean",]);
  const [brief, setBrief] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetch(`${API_BASE}/health`).then((r) => r.json()),
      fetch(`${API_BASE}/metadata`).then((r) => r.json()),
    ]).then(([h, m]) => {
      setHealth(h);
      setMetadata(m);
    }).catch(() => setError("Could not connect to FastAPI at http://127.0.0.1:8000"));
  }, []);

  const toggleSensor = (sensor) => {
    setSelectedSensors((prev) =>
      prev.includes(sensor) ? prev.filter((s) => s !== sensor) : [...prev, sensor]
    );
  };

  const generateBrief = async () => {
    if (selectedSensors.length === 0) {
      setError("Select at least one SHAP driver sensor.");
      return;
    }

    setLoading(true);
    setError("");

    try {
      const res = await fetch(`${API_BASE}/rag/brief`, {
        method: "POST",

        headers: { 
          "Content-Type": "application/json" 
        },

        body: JSON.stringify({
          predicted_rul: Number(predictedRul),
          top_shap_features: selectedSensors,
          top_k: 3,
        }),
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      setBrief(data);
    } 
    
    catch (err) {
      setError(`Failed to generate brief: ${err.message}`);
    } 
    
    finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-6 md:p-10">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-slate-800 pb-5">
          <div>
            <h1 className="text-3xl font-bold tracking-tight text-white">AeroPulse</h1>
            <p className="text-slate-400 text-sm mt-1">NASA C-MAPSS FD001 RUL Prediction &amp; Grounded RAG Copilot</p>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <span className={`px-3 py-1 rounded-full border ${
              health?.status === "ok" ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/40" : "bg-slate-800 text-slate-400 border-slate-700"
            }
            `}>API: {health?.status === "ok" ? "Online" : "Offline"}</span>
            <span className={`px-3 py-1 rounded-full border ${
              health?.model_loaded ? "bg-sky-500/15 text-sky-400 border-sky-500/40" : "bg-amber-500/15 text-amber-300 border-amber-500/40"
            }`}>XGBoost: {health?.model_loaded ? "Loaded" : "Unavailable"}</span>
          </div>
        </header>

        {error && (
          <div className="p-3 rounded-lg bg-red-500/15 border border-red-500/40 text-red-300 text-sm">{error}</div>
        )}

        {/* Model Metrics */}
        {metadata && (
          <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
              <p className="text-xs text-slate-400">Test RMSE</p>
              <p className="text-2xl font-semibold mt-1 text-white">{metadata.metrics.test_rmse}</p>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
              <p className="text-xs text-slate-400">Val RMSE</p>
              <p className="text-2xl font-semibold mt-1 text-white">{metadata.metrics.val_rmse}</p>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
              <p className="text-xs text-slate-400">Test PHM08</p>
              <p className="text-2xl font-semibold mt-1 text-white">{metadata.metrics.test_phm08}</p>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
              <p className="text-xs text-slate-400">Active Features</p>
              <p className="text-2xl font-semibold mt-1 text-white">{metadata.feature_columns.length}</p>
            </div>
          </section>
        )}

        {/* Copilot Input */}
        <section className="bg-slate-900 border border-slate-800 rounded-xl p-6 space-y-5">
          <h2 className="text-lg font-semibold text-white">Grounded Maintenance Brief Generator</h2>
          <div className="grid md:grid-cols-2 gap-6">
            <div>
              <label className="block text-sm text-slate-300 mb-2">
                Predicted RUL (cycles):{" "}
                <span className="font-semibold text-white">{predictedRul}</span>
              </label>
              <input
                type="range"
                min="0"
                max="125"
                step="0.5"
                value={predictedRul}
                onChange={(e) => setPredictedRul(e.target.value)}
                className="w-full accent-sky-500"
              />
              <div className="flex justify-between text-xs text-slate-500 mt-1">
                <span>0 (Failure)</span>
                <span>25 (Critical)</span>
                <span>125 (Healthy)</span>
              </div>
            </div>

            <div>
              <p className="text-sm text-slate-300 mb-2">Top SHAP Risk Drivers</p>
              <div className="flex flex-wrap gap-2">
                {SENSOR_OPTIONS.map((sensor) => {
                  const active = selectedSensors.includes(sensor);
                  return (
                    <button
                      key={sensor}
                      onClick={() => toggleSensor(sensor)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition ${
                        active
                          ? "bg-sky-500/20 text-sky-300 border-sky-500/60"
                          : "bg-slate-950 text-slate-400 border-slate-700 hover:border-slate-500"
                      }`}>{sensor}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <button
            onClick={generateBrief}
            disabled={loading}
            className="px-5 py-2.5 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white text-sm font-medium transition cursor-pointer">
            {loading ? "Retrieving checklists..." : "Generate Grounded Brief"}
          </button>
        </section>

        {/* Grounded Output */}
        {brief && (
          <section className="space-y-4">
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <p className="text-sm text-slate-200">{brief.summary}</p>
              <span className={`px-3 py-1 rounded-full text-xs font-semibold border w-fit ${
                STATUS_STYLES[brief.status] || STATUS_STYLES.NORMAL
              }`}>{brief.status}</span>
            </div>

            <div className="grid md:grid-cols-3 gap-4">
              {brief.retrieved_checklists.map((item) => (
                <div key={item.id} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-mono text-sky-400">{item.id}</span>
                    <span className="text-xs text-slate-400">score: {item.score}</span>
                  </div>
                  <h3 className="font-semibold text-white text-sm">{item.component}</h3>
                  <ul className="space-y-2 text-xs text-slate-300 list-disc pl-4">
                    {item.checklist.map((step, idx) => (<li key={idx}>{step}</li>))}
                  </ul>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}