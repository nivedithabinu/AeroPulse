<div align="center">

# AeroPulse

**Predictive Maintenance & Aircraft Health Copilot for Turbofan Engines**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://aero-pulse-five.vercel.app)
[![API Docs](https://img.shields.io/badge/API_Docs-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://aeropulse-yqtr.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React_19-Vite_8-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://vitejs.dev/)
[![XGBoost](https://img.shields.io/badge/XGBoost-RUL_Prediction-EC4B24?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![QLoRA](https://img.shields.io/badge/QLoRA-Qwen2.5--1.5B-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

</div>

<p>
  <strong>AeroPulse is an end-to-end predictive maintenance project for turbofan engines.</strong>
  It combines NASA C-MAPSS FD001 telemetry preprocessing, an XGBoost remaining useful life (RUL) model, SHAP-oriented risk-driver workflows, lightweight checklist retrieval, maintenance brief generation, MLflow experiment tracking, a QLoRA fine-tuning experiment, and a deployed React operations dashboard.
</p>

> AeroPulse is an engineering demonstration for learning and portfolio use. It is not an airworthiness decision system and must not replace approved maintenance manuals, OEM procedures, or qualified aviation personnel.

| Resource | Link |
| :--- | :--- |
| **Live Web App (Vercel)** | [aero-pulse-five.vercel.app](https://aero-pulse-five.vercel.app) |
| **Backend API (Render)** | [aeropulse-yqtr.onrender.com](https://aeropulse-yqtr.onrender.com) |
| **Interactive Swagger UI** | [aeropulse-yqtr.onrender.com/docs](https://aeropulse-yqtr.onrender.com/docs) |
| **Health Check Endpoint** | [aeropulse-yqtr.onrender.com/health](https://aeropulse-yqtr.onrender.com/health) |

## Problem statement & project overview

### The problem
Aircraft turbofan engines operate under extreme thermal and mechanical stress, where **unscheduled maintenance and unexpected in-flight failures** carry steep safety, operational, and financial costs. At the same time, **overly conservative fixed-schedule maintenance** pulls healthy engines offline early, wasting useful life and inflating turnaround costs.

While multivariate sensor telemetry (temperatures, pressures, fan speeds, flow ratios) captures gradual degradation over an engine's life cycle, raw sensor streams alone do not tell a maintenance engineer three critical things:
1. **How soon will this engine likely need attention?** (Remaining Useful Life, or RUL)
2. **Which subsystems or sensors are driving the risk?** (Explainability / attribution)
3. **What specific inspection steps should be performed next?** (Actionable, grounded procedures)

### The AeroPulse approach
**AeroPulse** bridges the gap between raw turbofan telemetry and line-maintenance triage in a single end-to-end workflow built on the **NASA C-MAPSS FD001** benchmark:

- **Predictive RUL estimation:** Models engine degradation with an `XGBRegressor` pipeline trained on rolling sensor statistics using unit-grouped splits (`GroupShuffleSplit`) to prevent engine-level data leakage.
- **Risk triage & attribution:** Buckets engines into explicit **NORMAL** (`>= 50` cycles), **WARNING** (`25–49` cycles), and **CRITICAL** (`< 25` cycles) bands while surfacing SHAP-oriented sensor risk drivers.
- **Grounded, API-key-free retrieval:** Uses a lightweight **NumPy TF-IDF + cosine similarity** index over local inspection checklists so maintenance briefs are tied to concrete checklist items without requiring external LLM API keys or GPU hosting.
- **Structured brief generation (experimental):** Pairs the deterministic copilot with a separate **QLoRA fine-tuning pipeline** (`Qwen/Qwen2.5-1.5B-Instruct`) that formats telemetry, triage severity, risk drivers, and retrieved checklists into standardized work-order briefs.

## Table of contents

- [Problem statement & project overview](#problem-statement--project-overview)
- [Project at a glance](#project-at-a-glance)
- [What the system does](#what-the-system-does)
- [Highlights](#highlights)
- [System architecture](#system-architecture)
- [Repository map](#repository-map)
- [Data and feature engineering](#data-and-feature-engineering)
- [Modeling approach](#modeling-approach)
- [Grounded maintenance copilot](#grounded-maintenance-copilot)
- [LoRA brief-generation experiment](#lora-brief-generation-experiment)
- [Application interface](#application-interface)
- [API reference](#api-reference)
- [Getting started](#getting-started)
- [Running the project](#running-the-project)
- [Experiment and artifact regeneration](#experiment-and-artifact-regeneration)
- [Evaluation and metrics](#evaluation-and-metrics)
- [Project status and known limitations](#project-status-and-known-limitations)
- [Acknowledgments and data](#acknowledgments-and-data)

## Project at a glance

| Area | Implementation |
|---|---|
| Dataset | NASA C-MAPSS FD001 turbofan engine degradation data |
| Primary prediction target | Remaining Useful Life (RUL), clipped at 125 cycles |
| Regression model | XGBoost `XGBRegressor` |
| Interpretability direction | SHAP-oriented risk-driver selection; SHAP is explored in notebook work |
| Retrieval | NumPy TF-IDF document index with cosine similarity |
| Backend | Python, FastAPI, Pydantic, Uvicorn (deployed on Render) |
| Frontend | React 19, Vite 8, React Router, TailwindCSS 4, Lucide React (deployed on Vercel) |
| Experiment tracking | MLflow |
| Generative experiment | QLoRA/PEFT (`Qwen/Qwen2.5-1.5B-Instruct`) dataset and Colab training notebook |
| Backend model artifacts | `backend/artifacts/xgb_rul.json`, `backend/artifacts/metadata.json` |

## What the system does

1. **Loads FD001 engine histories** containing unit identifiers, operating settings, cycle counts, and 21 sensor channels.
2. **Creates a target RUL** for training by measuring cycles remaining until engine failure, capped at 125 cycles.
3. **Removes low-variance sensors** and builds rolling mean and rolling standard-deviation features.
4. **Trains and evaluates XGBoost** with engine-unit-aware splitting so that records from the same engine do not appear in both training and validation partitions.
5. **Stores the trained model and serving metadata** for FastAPI.
6. **Accepts RUL and risk-driver inputs** through the maintenance copilot UI or API.
7. **Retrieves relevant local inspection checklists** using a dependency-light TF-IDF index.
8. **Returns a triage status and grounded brief** whose retrieved actions come from the local checklist corpus rather than an external generative API.
9. **Displays system health, model metadata, metrics, and active sensors** in a browser dashboard.

## Highlights

- Complete machine-learning workflow from raw tabular data to a live, deployed API (Render) and interactive SPA (Vercel).
- Leakage-aware validation based on engine units rather than individual rows.
- Piecewise/clipped RUL target construction for FD001.
- Rolling telemetry feature engineering: raw active sensors, rolling means, and rolling standard deviations.
- FastAPI model serving with lazy XGBoost loading, structured health/error reporting, and a lean Linux `backend/requirements.txt` (omitting Windows-only packages like `pywin32`).
- API-key-free retrieval: NumPy TF-IDF and cosine similarity run entirely locally with zero GPU overhead.
- Explicit triage bands: **NORMAL**, **WARNING**, and **CRITICAL**.
- MLflow experiment parameters and metrics.
- Completed QLoRA/PEFT fine-tuning experiment adapting `Qwen/Qwen2.5-1.5B-Instruct` for structured maintenance brief generation (val loss `0.8046 → 0.0921`).

## System architecture

```text
NASA C-MAPSS FD001
        |
        v
ml/preprocessing.py
- load FD001
- calculate capped RUL
- select active sensors
- build rolling features
        |
        v
ml/training.py + MLflow
- unit-grouped split
- XGBoost training
- RMSE / PHM08 evaluation
- export model + metadata
        |
        v
backend/artifacts/
- xgb_rul.json
- metadata.json
        |
        v
FastAPI (Render: aeropulse-yqtr.onrender.com)
- /health
- /metadata
- /predict
- /rag/brief
        |
        +-----------------------------------------+
        |                                         |
        v                                         v
React/Vite Operations UI                   Offline / GPU Experiment
(Vercel: aero-pulse-five.vercel.app)       QLoRA Qwen2.5-1.5B-Instruct
- landing page                             (notebooks/03_lora_brief_generator.ipynb)
- copilot workflow
- model and telemetry overview
```

The maintenance copilot currently combines a predicted RUL and selected SHAP-style sensor drivers with [the local checklist corpus](data/checklists/engine_inspection_checklists.json). The deployed backend RAG implementation is deterministic TF-IDF retrieval; it does not make an external model API call.

## Repository map

```text
AeroPulse/
├── backend/
│   ├── main.py                 # FastAPI application and API schemas
│   ├── rag.py                  # NumPy TF-IDF retrieval and grounded brief assembly
│   ├── requirements.txt        # Lean Linux runtime dependencies for Render
│   └── artifacts/
│       ├── metadata.json       # Active sensors, feature columns, metrics
│       └── xgb_rul.json        # Serialized XGBoost model
├── data/
│   ├── cmapss/                 # NASA C-MAPSS FD001 files
│   ├── checklists/             # Local maintenance checklist corpus (7 docs)
│   └── lora_train.jsonl        # 180 generated prompt/completion LoRA examples
├── frontend/
│   ├── src/
│   │   ├── api.js              # API base and fetch helpers
│   │   ├── App.jsx             # Routes and backend loading
│   │   ├── pages/              # Landing, Copilot, Overview
│   │   └── components/         # Navigation and shared UI
│   ├── dist/                   # Production build
│   ├── vercel.json             # SPA rewrite rules for client-side routing
│   └── package.json
├── ml/
│   ├── preprocessing.py        # Data loading and feature engineering
│   ├── training.py             # XGBoost/MLflow training workflow
│   └── build_lora_dataset.py   # Synthetic prompt/completion dataset builder
├── notebooks/
│   ├── 01_eda_and_sensors.ipynb
│   ├── 02_baseline_xgboost_shap.ipynb
│   └── 03_lora_brief_generator.ipynb
├── tests/                      # Reserved for automated tests
├── requirements.txt            # Broad local Python environment export
└── .gitignore
```

## Data and feature engineering

### NASA C-MAPSS FD001

The FD001 subset includes:

- `unit_id`: engine identity
- `time_cycles`: operating cycle
- `setting_1`, `setting_2`, `setting_3`: operating-setting channels
- `s1` through `s21`: sensor channels

The repository's processing code reads the raw files from `data/cmapss/`.

### RUL target

For every training row, AeroPulse calculates:

```text
RUL = max_cycles_for_unit - time_cycles
RUL = min(RUL, 125)
```

This piecewise-linear/capped target is a common FD001 modeling convention. A clamp prevents early-life engines from dominating the objective while the model is trained for useful remaining life.

### Sensor selection

`getActiveSensors()` removes sensors whose standard deviation is below `1e-4`. The checked-in metadata identifies 15 active sensors and 45 model inputs:

- 15 raw active sensor values
- 15 rolling means
- 15 rolling standard deviations

The rolling features are calculated independently per engine over 15 cycles, with a minimum window of one observation.

### Evaluation split

Training records are split with `GroupShuffleSplit` on `unit_id`, reserving 20% of engines for validation. This is designed to reduce optimistic leakage caused by multiple cycles from the same engine appearing in both partitions.

## Modeling approach

The baseline uses `XGBRegressor` with:

- 300 estimators
- learning rate `0.05`
- maximum depth `5`
- 80% row subsampling
- 80% column subsampling
- L2 regularization `1.0`
- random state `42`

### Metrics

- **RMSE**: overall absolute scale error in cycles.
- **PHM08 score**: NASA-style asymmetric scoring where late predictions are penalized differently from early predictions. Lower is better.

The repository's checked-in metadata reports validation/test metrics; values are recorded under [Evaluation and metrics](#evaluation-and-metrics).

### Explainability

The notebook and application concepts use SHAP/top-risk-driver terminology. The checked-in backend `POST /rag/brief` input accepts top SHAP feature names, and the UI presents selected sensor-derived drivers. In the UI, `s*_roll_mean` names are expanded to base sensor names for stronger retrieval context.

## Grounded maintenance copilot

The current copilot is intentionally local and API-key-free:

- Document text combines sensor, component, risk keywords, and checklist actions.
- Terms are tokenized with an alphanumeric/underscore regex.
- Each term receives TF-IDF weighting.
- Document vectors and query vectors are L2-normalized.
- Relevant documents are ranked using dot-product/cosine similarity.
- A maintenance brief is assembled from RUL, status, selected drivers, and retrieved checklist records.

Status thresholds are:

| Status | Predicted RUL |
|---|---|
| CRITICAL | `< 25` cycles |
| WARNING | `25 <= RUL < 50` cycles |
| NORMAL | `>= 50` cycles |

The retriever is designed for grounded presentation, not autonomous maintenance decisions. It should be described as a retrieval and briefing demonstration rather than a certified diagnostic system.

## LoRA brief-generation experiment

[The LoRA notebook](notebooks/03_lora_brief_generator.ipynb) explores parameter-efficient fine-tuning of a causal language model for concise maintenance briefs. The repository also includes a deterministic dataset builder (`ml/build_lora_dataset.py`) and 180 generated examples (`data/lora_train.jsonl`).

### Dataset builder (`ml/build_lora_dataset.py`)

- Uses the local checklist corpus (`data/checklists/engine_inspection_checklists.json`).
- Samples `CRITICAL`, `WARNING`, and `NORMAL` RUL bands.
- Generates prompts containing RUL, triage status, top SHAP-like drivers, and retrieved checklist text.
- Writes prompt/completion pairs to `data/lora_train.jsonl` using a fixed random seed (`42`).

### Training configuration

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Quantization:** 4-bit NF4 (`BitsAndBytesConfig`, double quantization, FP16 compute dtype)
- **LoRA config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **Split:** 90/10 train/eval (162 training / 18 validation examples)
- **Trainer:** Standard Hugging Face `Trainer` with `DataCollatorForLanguageModeling` (bypassing a TRL `SFTTrainer` fused LM head bug with `CausalLMOutputWithPast`)
- **Schedule:** 4 epochs, effective batch size 8 (`4 × 2` gradient accumulation), learning rate `2e-4`, FP16 on a **Colab T4 GPU** (84 global steps, `278.49s` runtime)

### Training curve

| Epoch | Training Loss | Validation Loss |
| :---: | :---: | :---: |
| 1 | `1.312757` | `0.804614` |
| 2 | `0.341610` | `0.200920` |
| 3 | `0.133504` | `0.114858` |
| 4 | `0.092395` | `0.092144` |

Final overall training loss: `0.6127` · `total_flos`: `2.62e15`.

### Sample LoRA-tuned output

```text
Severity: NORMAL (115.7 cycles remaining)
Root Cause Drivers: s11_roll_mean, s15_roll_mean, s4_roll_mean
Immediate Actions:
- [CHK-GEN-RUL] General High-Risk RUL Triage (< 25 cycles): Place engine on watch list and schedule immediate borescope & oil sample analysis.
- [CHK-T30-S3] HPC Outlet Temperature (T30): Perform borescope inspection of high-pressure compressor (HPC) stages for tip-clearance wear.
Dispatch Guidance: No immediate action required: continue routine telemetry monitoring.
```

> **Note:** In the synthetic dataset, checklists are currently sampled randomly across bands, which occasionally pairs a `NORMAL` engine with `[CHK-GEN-RUL]` (`< 25 cycles`). The model faithfully adheres to the target format and retrieved context; strictly filtering checklists by RUL band is listed in the Roadmap. The live deployed AeroPulse backend serves the fast, zero-GPU NumPy TF-IDF retriever rather than this Colab-trained adapter.

## Application interface

The React application provides:

### Landing
Project introduction and navigation into the copilot and system overview.

### Maintenance Copilot
- RUL slider from 0–125 cycles.
- Live `NORMAL` / `WARNING` / `CRITICAL` preview.
- Selectable top sensor risk drivers.
- Grounded brief generation.
- Retrieved checklist cards with component, severity threshold, score, and actionable steps.
- Checklist step completion state.

### Model and Telemetry Overview
- Backend health status.
- XGBoost load status.
- RAG document count.
- Feature-pipeline metadata.
- Checked-in evaluation metrics.
- Active sensor list.

The frontend API base defaults to `http://127.0.0.1:8000` and is overridden in production with `VITE_API_URL=https://aeropulse-yqtr.onrender.com`.

## API reference

Start FastAPI locally (or use `https://aeropulse-yqtr.onrender.com/docs`) for interactive Swagger/OpenAPI documentation.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service running message |
| `GET` | `/health` | Service status, model load state, RAG document count |
| `GET` | `/metadata` | Active sensors, 45 feature columns, settings, metrics |
| `POST` | `/rag/brief` | Generate a status and RAG-backed maintenance brief |
| `POST` | `/predict` | Run XGBoost prediction and return a generated brief |

### Example RAG brief request

```bash
curl -X POST "[https://aeropulse-yqtr.onrender.com/rag/brief](https://aeropulse-yqtr.onrender.com/rag/brief)" \
  -H "Content-Type: application/json" \
  -d '{"predicted_rul":8.4,"top_shap_features":["s3_roll_mean","s2_roll_mean","s9_roll_mean"],"top_k":3}'
```

### Example RAG response shape

```json
{
  "status": "CRITICAL",
  "predicted_rul": 8.4,
  "top_shap_features": ["s3_roll_mean", "s2_roll_mean", "s9_roll_mean"],
  "summary": "Status: CRITICAL | Predicted RUL: 8.4 cycles. Top SHAP risk drivers: ...",
  "retrieved_checklists": []
}
```

`retrieved_checklists` contains document IDs, sensors, components, similarity scores, severity thresholds, and checklist actions.

### Example prediction request

`POST /predict` expects every name in `feature_columns` from `GET /metadata`.

```json
{
  "features": {
    "s2": 642.2,
    "s3": 1589.7
  },
  "top_shap_features": ["s3_roll_mean", "s2_roll_mean", "s9_roll_mean"]
}
```

The example is intentionally incomplete: production requests must include all 45 keys listed by metadata.

## Getting started

### Prerequisites

- Python 3.11+ is recommended for local development.
- Node.js and npm for the frontend.
- A virtual environment.
- NASA C-MAPSS FD001 files under `data/cmapss/`.
- A trained or checked-in XGBoost artifact at `backend/artifacts/xgb_rul.json`.

> The repository includes a broad exported `requirements.txt` and a lean backend-specific `backend/requirements.txt` (`fastapi`, `uvicorn`, `pydantic`, `numpy`, `xgboost`, `scikit-learn`). Prefer the smaller file for API-only setup and Linux deployments (like Render).

### Clone

```bash
git clone [https://github.com/nivedithabinu/AeroPulse.git](https://github.com/nivedithabinu/AeroPulse.git)
cd AeroPulse
```

### Python environment

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
python -m pip install mlflow pandas shap
```

For notebooks and training, additional packages may be required:

```powershell
python -m pip install pandas matplotlib seaborn scikit-learn xgboost shap mlflow jupyter
```

On Windows, an XGBoost DLL/load failure is handled by FastAPI startup as a reported model-load error where possible. If the model cannot load, `/health` returns model status and `POST /predict` returns `503`.

### Frontend environment

```bash
cd frontend
npm install
```

## Running the project

### Start FastAPI

From the project root:

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

The backend listens on `http://127.0.0.1:8000` by default.

Useful checks:

```text
[http://127.0.0.1:8000/](http://127.0.0.1:8000/)
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
[http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
[http://127.0.0.1:8000/metadata](http://127.0.0.1:8000/metadata)
```

### Start React

In a second terminal:

```bash
cd frontend
npm run dev
```

Open the URL printed by Vite (normally `http://localhost:5173`).

To point the frontend at another backend:

```powershell
$env:VITE_API_URL="[http://127.0.0.1:8000](http://127.0.0.1:8000)"
npm run dev
```

### Frontend build and lint

```bash
cd frontend
npm run build
npm run lint
```

## Experiment and artifact regeneration

### Train XGBoost and export artifacts

```bash
cd ml
python training.py
```

Training writes artifacts to `backend/artifacts/` and may start MLflow tracking using the local MLflow default configuration. Launch the local UI with:

```bash
mlflow ui
```

### Generate LoRA examples

```bash
python ml/build_lora_dataset.py
```

This writes `data/lora_train.jsonl` (180 grounded examples).

### Run notebooks

```bash
jupyter lab
```

Notebook caveats:

- `01_eda_and_sensors.ipynb` uses a relative `../data/cmapss` path and is intended to run from `notebooks/`.
- `02_baseline_xgboost_shap.ipynb` contains `/content`-style data paths and may require path changes for a local run.
- `03_lora_brief_generator.ipynb` is designed around an upload/Colab T4 GPU layout and `/content` paths.

## Evaluation and metrics

The checked-in [model metadata](backend/artifacts/metadata.json) reports:

| Partition | RMSE | PHM08 |
|---|---:|---:|
| Validation | `16.586` | `27052.94` |
| Test | `17.975` | `843.31` |

These values should be interpreted in repository context:

- The test score uses the last record per test engine and the official RUL answer key.
- PHM08 is asymmetric and sensitive to error direction.
- Cross-run values may differ with environment, package versions, or training changes.

## Project status and known limitations

- **Tests directory is currently empty:** add API, preprocessing, RAG, and frontend tests before production-level claims.
- **Notebook path assumptions:** preprocessing uses `data/cmapss`; the XGBoost and LoRA notebooks use `/content` paths for Colab.
- **Partial frontend/backend workflow integration:** the React copilot calls `/rag/brief`, while `/predict` exists in FastAPI for direct model inference.
- **`POST /predict` input validation:** validates missing metadata feature columns but not physical sensor ranges beyond Pydantic conversion.
- **CORS is permissive:** `allow_origins=["*"]` is suitable for demo use but should be narrowed to the Vercel origin for stricter security.
- **No authentication or authorization:** appropriate for a portfolio demo, not a multi-user maintenance system.
- **No license file:** add one (e.g., MIT) if intended for public redistribution.
- **LoRA dataset band filtering:** `ml/build_lora_dataset.py` randomly pairs checklists across bands, occasionally surfacing `< 25 cycles` checklists for `NORMAL` engines.
- **No certified aviation data integration:** checklist content and sensor mappings are demonstration material.
- **Broad root `requirements.txt`:** the root file is a full environment snapshot; Render uses the curated `backend/requirements.txt` (including `scikit-learn` for `XGBRegressor` and excluding Windows-only `pywin32`).

## Acknowledgments and data

- NASA C-MAPSS FD001 dataset.
- XGBoost, scikit-learn, pandas, NumPy, SHAP, and MLflow.
- FastAPI, Pydantic, and Uvicorn.
- React, Vite, React Router, TailwindCSS, and Lucide React.
- Hugging Face `transformers`, `peft`, `bitsandbytes`, `datasets`, and `accelerate`.