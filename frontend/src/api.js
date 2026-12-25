export const API_BASE = import.meta.env.VITE_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

export async function fetchHealth() {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error(`Health check failed (${res.status})`);
    return res.json();
}

export async function fetchMetadata() {
    const res = await fetch(`${API_BASE}/metadata`);
    if (!res.ok) throw new Error(`Metadata failed (${res.status})`);
    return res.json();
}

export async function fetchRagBrief({ predicted_rul, top_shap_features, top_k = 3 }) {
    const res = await fetch(`${API_BASE}/rag/brief`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ predicted_rul, top_shap_features, top_k }),
    });
    
    if (!res.ok) throw new Error(`Brief request failed (${res.status})`);
    return res.json();
}