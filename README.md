# Promo Planner — Multi-Agent CPG Trade Promotion Prototype

Working prototype for **Case Study 1: CPG Trade Promotion Planning** (`docs/case_study_1.md`). It proposes next quarter's trade promotion calendar per retailer with forecast intervals, ROI, pure-Python rationale, and independent pass/fail checks across all 8 retailer contract rules. A **category manager** must approve before anything is written to the mock retailer TPM system.

> **Honest note:** All sales, contracts, and reviews are **synthetic data** (40 SKUs × 3 retailers × 10 stores × 208 weeks). On Y4-Q4 ground truth, forecasting beats the simulated planner by **20.95 WAPE pts**, but the model's profit estimate is too optimistic (`+₹4.30L` model vs **`+₹22,833`** true net profit, `18.0%` of the `+₹1,27,018` oracle; `+₹65.65` for the prioritized new-flavour demo scenario after guarding the bonus). Store tests are required before real rollout.

## Quick Start (Offline Mock Mode)

### 1. Install dependencies (Python 3.12 + Node.js)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
npm.cmd --prefix frontend install
```

### 2. Generate synthetic data (first run only)
```powershell
.venv\Scripts\python.exe -m backend.data.generator
```

### 3. Run the test suite (offline, never reads `data/ground_truth/`)
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 4. Run the 50-scenario release gate
```powershell
.venv\Scripts\python.exe -m eval.gate
```

### 5. Launch the web app (2 terminals)
```powershell
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000)
.venv\Scripts\python.exe -m uvicorn backend.api.main:app --reload --port 8000

# Terminal 2 — React + Vite frontend (http://127.0.0.1:5173)
npm.cmd --prefix frontend run dev
```

### Optional: Docker Compose
```powershell
docker compose up --build
```
Starts with `LLM_PROVIDER=mock` and `SHADOW_MODE=true` by default.

## Optional: Live Gemini Mode
Copy your keys into a local `.env` (git-ignored — never commit):
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=<your-key>
GEMINI_MODEL_SMALL=gemini-3.1-flash-lite
GEMINI_MODEL_MAIN=gemini-3.5-flash-lite
GEMINI_EMBED_MODEL=gemini-embedding-001
```
All calls are disk-cached (`.llm_cache/`), rate-limited, and logged to `logs/llm_calls.jsonl`.

## Project Layout
- `backend/core/` — config, Pydantic schemas, `money.py`, independent 8-rule `constraints.py`
- `backend/data/` — 208-week synthetic data generator, SQLite store, contract PDF & review generators
- `backend/ml/` — LightGBM baseline, empirical Bayes hierarchical log-log uplift, Monte Carlo intervals, rolling-origin backtest, `retrain.py`
- `backend/opt/` — `candidates.py` (stable `hashlib` seed, guarded priority bonus), `model_cache.py` (snapshot cache), OR-Tools MIP `solver.py`, `rules_baseline.py`
- `backend/llm/` — `client.py`, PDF `contracts.py`, hybrid `rag.py`, `intent.py`, placeholder-grounded `narrative.py`
- `backend/agents/` — LangGraph orchestrator-worker `graph.py`, `permissions.py`, HMAC `approval.py`, SQLite `state.py`
- `backend/api/main.py` — FastAPI server enforcing roles, pure-Python rationale, all 8 rule checks, report-driven `/api/quality`
- `frontend/` — 5 calm screens: Plan, Calendar, Approve, Contracts, Quality
- `eval/` — `gate.py` (50 scenarios), ground-truth evals, GenAI live evals (only `eval/` may read `data/ground_truth/`)
- `docs/` — `SPEC.md`, `case_study_1.md`, `AGENT_GRAPH.md`, `PHASE4_DIAGNOSIS.md`, `PHASE5_NOTES.md`, `DEPLOYMENT.md`
