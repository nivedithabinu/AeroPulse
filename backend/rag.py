import json
import math
import re

from pathlib import Path
from collections import Counter

import numpy as np 

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKLISTS_PATH = PROJECT_ROOT / "data" / "checklists" / "engine_inspection_checklists.json"
METADATA_PATH = PROJECT_ROOT / "backend" / "artifacts" / "metadata.json"

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")

def tokenize(text: str) -> list[str]:
    return [i.lower() for i in TOKEN_PATTERN.findall(text)]

class NumPyChecklistRAG:
    """Lightweight, API-key-free TF-IDF cosine-similarity retriever over engine checklist."""
    def __init__(self, checklists_path: Path = CHECKLISTS_PATH):
        with open(checklists_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)
        
        # Building corpus text per document
        self.doc_texts = [f"{i['sensor']} {i['component']} {i['risk_keywords']} {' '.join(i['checklist'])}" for i in self.docs]
        tokenized = [tokenize(i) for i in self.doc_texts]
        
        # Vocabulary and IDF
        vocabulary = sorted({j for i in tokenized for j in i})
        self.vocab_index = {j: i for i, j in enumerate(vocabulary)}
        n_documents = len(self.docs)
        
        df = Counter()
        for i in tokenized:
            for j in set(i):
                df[j] = df[j]+1
        
        self.idf = np.array([math.log((1+n_documents) / (1+df[j]))+1.0 for j in vocabulary], dtype=np.float32,)
        
        # Document TF-IDF matrix (L2-normalized)
        self.matrix = np.zeros((n_documents, len(vocabulary)), dtype=np.float32)
        for i, j in enumerate(tokenized):
            counts = Counter(j)
            for k, x in counts.items():
                column_i = self.vocab_index[k]
                self.matrix[i, column_i] = (1.0+math.log(x))*self.idf[column_i]
        
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)+1e-12
        self.matrix = self.matrix/norms
        
    def encode(self, query: str) -> np.ndarray:
        tokens = tokenize(query)
        vector = np.zeros(len(self.vocab_index), dtype=np.float32)
        counts = Counter(tokens)
        
        for i, j in counts.items():
            if i in self.vocab_index:
                column_i = self.vocab_index[i]
                vector[column_i] = (1.0+math.log(j))*self.idf[column_i]
        
        norm = np.linalg.norm(vector)+1e-12
        return vector/norm
    
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        q_vector = self.encode(query)
        scores = self.matrix @ q_vector
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        
        for i in top_indices:
            doc = self.docs[i]
            results.append(
                {
                    "id": doc["id"],
                    "sensor": doc["sensor"],
                    "component": doc["component"],
                    "score": round(float(scores[i]), 4),
                    "severity_threshold": doc["severity_threshold"],
                    "checklist": doc["checklist"],
                }
            )
        
        return results
    
    def generate_grounded_brief(self, predicted_rul: float, top_shap_features: list[str], top_k: int = 3) -> dict:
        """Build a grounded maintenance brief strictly from model output and retrieved checklists."""
        # Expand rolling feature names (e.g., s3_roll_mean -> s3) for stronger retrieval
        base_sensors = {i.split("_")[0] for i in top_shap_features}
        query = f"RUL {predicted_rul:.1f} {' '.join(top_shap_features)} {' '.join(base_sensors)}"
        
        if predicted_rul<25:
            query = query + " critical RUL triage"

        hits = self.retrieve(query, top_k=top_k)

        status = "CRITICAL" if predicted_rul<25 else ("WARNING" if predicted_rul<50 else "NORMAL")
        summary = (
            f"Status: {status} | Predicted RUL: {predicted_rul:.1f} cycles. "
            f"Top SHAP risk drivers: {', '.join(top_shap_features)}."
        )

        return {
            "status": status,
            "predicted_rul": round(float(predicted_rul), 2),
            "top_shap_features": top_shap_features,
            "summary": summary,
            "retrieved_checklists": hits,
        }


if __name__ == "__main__":
    rag = NumPyChecklistRAG()
    brief = rag.generate_grounded_brief(predicted_rul=8.4, top_shap_features=["s3_roll_mean", "s2_roll_mean", "s9_roll_mean"], top_k=3,)
    print(brief["summary"])
    
    for i in brief["retrieved_checklists"]:
        print(f"\n[{i['id']}] {i['component']} (score={i['score']})")
        
        for j in i["checklist"]:
            print(f"  - {j}")