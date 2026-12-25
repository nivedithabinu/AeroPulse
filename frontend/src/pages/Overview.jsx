import { Database, Layers, Server } from "lucide-react";

export default function Overview({ health, metadata }) {
    const sensors = metadata?.active_sensors || [];
    const metrics = metadata?.metrics;
    return (
    <div className="max-w-6xl mx-auto px-5 py-10 space-y-8">
        <div>
            <h1 className="text-3xl font-bold text-white tracking-tight">Model &amp; Telemetry Overview</h1>
            <p className="text-slate-400 text-sm mt-1">
                Live metadata served from FastAPI <code>GET /metadata</code> and{" "}
                <code>GET /health</code>.
            </p>
        </div>
        
        {/* System Status */}
        <div className="grid md:grid-cols-3 gap-4">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
            <div className="flex items-center gap-2 text-sky-400 text-xs font-medium">
                <Server className="h-4 w-4" /> FastAPI Service
            </div>
            <p className="text-xl font-bold text-white">{health?.status === "ok" ? "Operational" : "Offline"}</p>
            <p className="text-xs text-slate-400">XGBoost loaded: {health?.model_loaded ? "Yes" : "No"}</p>
            </div>
            
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
            <div className="flex items-center gap-2 text-sky-400 text-xs font-medium">
                <Database className="h-4 w-4" /> RAG Knowledge Base
            </div>
            <p className="text-xl font-bold text-white tabular-nums">{health?.rag_documents ?? 7} Checklists</p>
            <p className="text-xs text-slate-400">NumPy TF-IDF cosine retriever (no external API keys)</p>
            </div>
            
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
            <div className="flex items-center gap-2 text-sky-400 text-xs font-medium">
                <Layers className="h-4 w-4" /> Feature Pipeline
            </div>
            <p className="text-xl font-bold text-white tabular-nums">{metadata?.feature_columns?.length ?? 45} Features</p>
            <p className="text-xs text-slate-400">
                Window: {metadata?.rolling_window ?? 15} • RUL cap:{" "}{metadata?.max_rul ?? 125}
            </p>
            </div>
        </div>
        
        {/* Metrics Table */}
        {metrics && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
                <h2 className="font-semibold text-white">FD001 Evaluation Metrics</h2>
                <div className="grid sm:grid-cols-3 gap-4">
                    <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                    <p className="text-xs text-slate-400">Validation RMSE</p>
                    <p className="text-2xl font-bold text-white tabular-nums mt-1">{metrics.val_rmse}</p>
                    </div>
                    
                    <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                    <p className="text-xs text-slate-400">Test RMSE</p>
                    <p className="text-2xl font-bold text-white tabular-nums mt-1">{metrics.test_rmse}</p>
                    </div>
                    
                    <div className="p-4 rounded-xl bg-slate-950/70 border border-slate-800">
                    <p className="text-xs text-slate-400">Test PHM08</p>
                    <p className="text-2xl font-bold text-white tabular-nums mt-1">{metrics.test_phm08}</p>
                    </div>
                </div>
            </div>
        )}
        
        {/* Active Sensors */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
        <h2 className="font-semibold text-white">Active FD001 Sensors ({sensors.length})</h2>
        <div className="flex flex-wrap gap-2">
            {sensors.map((sensor) => (
                <span key={sensor} className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono text-sky-300">{sensor}</span>
            ))}
        </div>
        </div>
    </div>
    );
}