import json
import numpy as np 

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rag import NumPyChecklistRAG

BACKEND_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "xgb_rul.json"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

app = FastAPI(
    title="AeroPulse Predictive Maintenance API",
    description="RUL prediction and grounded NumPy TF-IDF RAG copilot for NASA C-MAPSS FD001.",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],)

# Loading metadata and RAG at startup
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    METADATA = json.load(f)

RAG = NumPyChecklistRAG()

# Lazy-load XGBoost so the server still starts cleanly on Windows machines blocking xgboost.dll
MODEL = None
MODEL_LOAD_ERROR: Optional[str] = None
try:
    import xgboost as xgb
    
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))
    
    MODEL = model

except Exception as e:
    MODEL_LOAD_ERROR = str(e)

class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Dictionary mapping the 45 feature names from /metadata to numeric values.",
    )
    
    top_shap_features: Optional[list[str]] = Field(
        default=None,
        description="Optional list of top SHAP feature names to steer checklist retrieval.",
    )

class BriefRequest(BaseModel):
    predicted_rul: float = Field(
        ..., 
        ge=0, 
        description="Predicted Remaining Useful Life in cycles."
    )
    
    top_shap_features: list[str] = Field(
        ..., 
        min_length=1, 
        description="Top risk-driving features from SHAP."
    )
    
    top_k: int = Field(default=3, ge=1, le=7)

@app.get("/")
def root():
    return {"message": "AeroPulse API is running. Visit /docs for Swagger UI."}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_load_error": MODEL_LOAD_ERROR,
        "rag_documents": len(RAG.docs),
    }
    
@app.get("/metadata")
def get_metadata():
    return METADATA

@app.post("/rag/brief")
def get_rag_brief(payload: BriefRequest):
    return RAG.generate_grounded_brief(predicted_rul=payload.predicted_rul, top_shap_features=payload.top_shap_features, top_k=payload.top_k,)

@app.post("/predict")
def predict(payload: PredictRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail=f"XGBoost model could not be loaded in this environment: {MODEL_LOAD_ERROR}",)
    
    featureColumns = METADATA["feature_columns"]
    missing = [i for i in featureColumns if i not in payload.features]
    
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required features ({len(missing)}): {missing[:5]}",)
    
    j = np.array([[payload.features[i] for i in featureColumns]], dtype=np.float32)
    predicted_rul = float(max(0.0, MODEL.predict(j)[0]))
    
    top_drivers = payload.top_shap_features or ["s3_roll_mean", "s2_roll_mean", "s9_roll_mean"]
    brief = RAG.generate_grounded_brief(predicted_rul=predicted_rul, top_shap_features=top_drivers, top_k=3,)
    
    return brief