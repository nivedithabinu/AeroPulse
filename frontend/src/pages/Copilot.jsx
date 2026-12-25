import { useState } from "react";
import { AlertTriangle, CheckSquare, Loader2, ShieldAlert, Square } from "lucide-react";
import { fetchRagBrief } from "../api";

const SENSOR_OPTIONS = [
    { id: "s2_roll_mean", label: "s2 • LPC Temp (T24)" },
    { id: "s3_roll_mean", label: "s3 • HPC Temp (T30)" },
    { id: "s4_roll_mean", label: "s4 • LPT Temp (T50)" },
    { id: "s9_roll_mean", label: "s9 • Core Speed (NRc)" },
    { id: "s11_roll_mean", label: "s11 • HPC Press (Ps30)" },
    { id: "s15_roll_mean", label: "s15 • Bypass Ratio (BPR)" },
];

const STATUS_META = {
    CRITICAL: {
        badge: "bg-red-500/15 text-red-400 border-red-500/40",
        bar: "from-red-500 to-rose-400",
        label: "CRITICAL",
    },
    
    WARNING: {
        badge: "bg-amber-500/15 text-amber-300 border-amber-500/40",
        bar: "from-amber-500 to-yellow-400",
        label: "WARNING",
    },
    
    NORMAL: {
        badge: "bg-emerald-500/15 text-emerald-400 border-emerald-500/40",
        bar: "from-emerald-500 to-sky-400",
        label: "NORMAL",
    },
};

export default function Copilot() {
    const [predictedRul, setPredictedRul] = useState(8.4);
    const [selectedSensors, setSelectedSensors] = useState(["s3_roll_mean", "s2_roll_mean","s9_roll_mean",]);
    const [brief, setBrief] = useState(null);
    const [checked, setChecked] = useState({});
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    
    const liveStatus = predictedRul < 25 ? "CRITICAL" : predictedRul < 50 ? "WARNING" : "NORMAL";
    const pct = Math.min(100, Math.max(0, (predictedRul / 125) * 100));
    
    const toggleSensor = (id) => {
        setSelectedSensors((prev) => prev.includes(id) ? prev.filter((s) => s !== id) : [...prev, id]);
    };
    
    const toggleStep = (key) => {
        setChecked((prev) => ({ ...prev, [key]: !prev[key] }));
    };
    
    const handleGenerate = async () => {
        if (selectedSensors.length === 0) {
            setError("Select at least one SHAP risk driver.");
            return;
        }
        
        setLoading(true);
        setError("");
        setChecked({});
        
        try {
            const data = await fetchRagBrief({
                predicted_rul: Number(predictedRul),
                top_shap_features: selectedSensors,
                top_k: 3,
            });
            
            setBrief(data);
    } 
    
    catch (err) {
        setError(err.message);
    } 
    
    finally {
        setLoading(false);
    }
};

return (
<div className="max-w-6xl mx-auto px-5 py-10 space-y-8">
    <div>
        <h1 className="text-3xl font-bold text-white tracking-tight">Maintenance Copilot</h1>
        <p className="text-slate-400 text-sm mt-1">Adjust predicted RUL and top SHAP drivers to retrieve grounded inspection work orders from the local NumPy TF-IDF index.</p>
    </div>
    
    {error && (
        <div className="flex items-center gap-2 p-3.5 rounded-xl bg-red-500/15 border border-red-500/40 text-red-300 text-sm">
            <AlertTriangle className="h-4 w-4 shrink-0" />{error}
        </div>
    )}

    {/* Control Panel */}
    <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-5">
        <div className="flex items-center justify-between">
            <span className="text-sm font-medium text-slate-300">Predicted RUL</span>
            <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${STATUS_META[liveStatus].badge}`}>{liveStatus}</span>
        </div>

        <div className="flex items-baseline gap-2">
            <span className="text-5xl font-bold text-white tabular-nums">{Number(predictedRul).toFixed(1)}</span>
            <span className="text-slate-400 text-sm">cycles remaining</span>
        </div>

        <div className="space-y-2">
            <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                <div className={`h-full bg-gradient-to-r ${STATUS_META[liveStatus].bar} transition-all duration-150`} style={{ width: `${pct}%` }}/>
            </div>

            <input
            type="range"
            min="0"
            max="125"
            step="0.5"
            value={predictedRul}
            onChange={(e) => setPredictedRul(Number(e.target.value))}
            className="w-full accent-sky-500 cursor-pointer"/>

            <div className="flex justify-between text-[11px] text-slate-500">
                <span>0 (Failure)</span>
                <span>25 (Critical)</span>
                <span>50 (Warning)</span>
                <span>125 (Cap)</span>
            </div>
        </div>
    </div>
    
    <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/70 p-6 flex flex-col justify-between gap-5">
    <div className="space-y-3">
        <p className="text-sm font-medium text-slate-300">Top SHAP Risk Drivers ({selectedSensors.length} selected)</p>
        <div className="grid sm:grid-cols-2 gap-2.5">
            {SENSOR_OPTIONS.map(({ id, label }) => {
                const active = selectedSensors.includes(id);
                return (
                <button
                key={id}
                onClick={() => toggleSensor(id)}
                className={`flex items-center justify-between px-3.5 py-2.5 rounded-xl text-left border text-xs transition cursor-pointer ${
                active ? "bg-sky-500/15 border-sky-500/50 text-sky-200" : "bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-600"}`}>
                    <span className="font-medium">{label}</span>
                    <span className={`h-2 w-2 rounded-full ${
                        active ? "bg-sky-400" : "bg-slate-700"
                    }`}/>
                </button>
                );
            })}
        </div>
    </div>
    
    <button
    onClick={handleGenerate}
    disabled={loading}
    className="w-full sm:w-fit inline-flex items-center justify-center gap-2 px-6 py-3 rounded-xl bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-sm transition cursor-pointer shadow-lg shadow-sky-500/15">
        {loading ? (
            <>
            <Loader2 className="h-4 w-4 animate-spin" />Retrieving Checklists...
            </>
        ) : (
        <>
        <ShieldAlert className="h-4 w-4" />Generate Grounded Brief</>
    )}
    </button>
    </div>
    </div>
    
    {/* Results */}
    {brief && (
        <div className="space-y-5">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <p className="text-sm text-slate-200">{brief.summary}</p>
            <span className={`px-3 py-1 rounded-full text-xs font-semibold border w-fit ${
                STATUS_META[brief.status]?.badge || STATUS_META.NORMAL.badge
            }`}>{brief.status}</span>
        </div>

        <div className="grid md:grid-cols-3 gap-5">
            {brief.retrieved_checklists.map((item) => (
                <div key={item.id} className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4 flex flex-col">
                    <div className="flex items-start justify-between gap-2">
                        <span className="text-xs font-mono text-sky-400 bg-sky-500/10 border border-sky-500/20 px-2 py-0.5 rounded-md">{item.id}</span>
                        <span className="text-[11px] font-mono text-slate-400">score {item.score}</span>
                    </div>
                    
                    <div>
                        <h3 className="font-semibold text-white text-sm">{item.component}</h3>
                        <p className="text-[11px] text-slate-500 mt-0.5">Sensor threshold: {item.severity_threshold}</p>
                    </div>
                    
                    <ul className="space-y-2.5 text-xs text-slate-300 flex-1">
                        {item.checklist.map((step, idx) => {
                            const key = `${item.id}-${idx}`;
                            const done = Boolean(checked[key]);
                            
                            return (
                            <li key={key}>
                                <button onClick={() => toggleStep(key)} className={`flex items-start gap-2 text-left transition cursor-pointer ${
                                    done ? "text-slate-500 line-through" : "text-slate-300 hover:text-white"
                                }`}>
                                    
                                    {done ? (
                                        <CheckSquare className="h-3.5 w-3.5 text-emerald-400 shrink-0 mt-0.5" />
                                    ) : (
                                    <Square className="h-3.5 w-3.5 text-slate-600 shrink-0 mt-0.5" />
                                    )}
                                    <span>{step}</span>
                                </button>
                            </li>
                        );
                    })}
                    </ul>
                </div>
            ))}
            </div>
        </div>
    )}
    </div>
    );
}