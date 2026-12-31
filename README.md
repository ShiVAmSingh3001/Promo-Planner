# Promo Planner — Multi-Agent CPG Trade Promotion Planning

**Live Demo:** https://promo-planner-eosin.vercel.app/ *(first load may take ~30–50s if the free-tier backend is waking from sleep)*

A working, end-to-end prototype for **Case Study 1: CPG Trade Promotion Planning** (`docs/case_study_1.md`). Given a planner's natural-language request, the system proposes next quarter's trade promotion calendar per retailer with **P10–P90 forecast intervals**, **consistent ROI**, **pure-Python rationale**, and an **independent PASS/FAIL check across all 8 retailer contract rules**. A **category manager** must approve before anything is written to the mock retailer TPM system.

> **Honest Headline:** All data, contracts, and reviews are **synthetic** (40 SKUs × 3 retailers × 10 stores × 208 weeks). On Y4-Q4 rolling-origin backtests, forecasting beats the simulated planner by **`+20.95` WAPE points** (`5.84%` vs `26.79%`) with **`0/50`** constraint violations. However, the model's profit estimate is **too optimistic** (`+₹4.30L` model vs **`+₹22,833`** true net profit = **`18.0%`** of the `+₹1,27,018` perfect-knowledge oracle; **`+₹65.65`** true profit on the guarded new-flavour demo scenario). **Controlled store tests are required before real rollout.**

---

## 1. The Problem

A snacks manufacturer sells **400 SKUs** across **3 retail chains** (~1,200 stores). Trade spend consumes roughly **20% of gross revenue**, yet post-event reviews show **most promotions do not break even**.

- **Slow cycle:** quarterly calendars take **3–4 weeks** in spreadsheets starting from last year's plan.
- **Hidden costs:** baseline subsidy (discount given to shoppers who would have bought anyway), fixed display/feature fees, **2-week post-promo pantry-loading dip**, and **sister-SKU cannibalization** are ignored.
- **Late rule failures:** retailer terms (budgets, weekly slot limits, margin floors, blackout weeks) are caught after commitments.
- **Decision owner:** **Category Manager** (approves plans before anything reaches a retailer). Planners build and iterate scenarios.

### Why More Sales Can Lose Money (Worked Example)
Suppose regular price gives unit margin `m = ₹8`, supplier funding `f = ₹2`, baseline `b = 1,000` units, promo volume `u = 1,600` (**+60% lift!**), display/feature fees `= ₹500`, and post-promo dip `= 150` units:

| Line Item | Formula | Amount |
|---|---|---:|
| Incremental Gross Profit (IGP) | `(1,600 − 1,000) × (8 − 2) − cannib` | **+₹3,600** |
| Economic Promo Cost | `1,000 × 2 + 500 + 150 × 8` | **₹3,700** |
| **Net Profit** | `IGP − Promo Cost` | **−₹100** |
| **ROI** | `(IGP − Promo Cost) / Promo Cost` | **−2.7%** |

*Trade spend* (`u × f + fees`, cash paid to the retailer) is deliberately tracked separately from *economic promo cost* (which adds baseline subsidy and post-promo dip).

---

## 2. Case Study 1 — Five Success Metrics vs. Targets

| # | Metric | Target | Measured Result | Status | Honest Notes |
|---:|---|---|---|---|---|
| 1 | Forecast WAPE on promo weeks | Beats planner by 15+ pts | **`+20.95 pts`** (`5.84%` vs `26.79%`) | **PASS** | 4-fold rolling origin; promo P10–P90 cov. `83.8%`, all `79.9%` |
| 2 | Incremental gross profit vs last year | Positive at equal spend | **`−₹7,69,488`** true IGP delta | **NOT MET (CAPPED)** | Optimizer spend capped at `₹14.65L` vs LY `₹49.43L` (not equal spend). Net profit: `+₹22,833` vs LY `−₹15,49,805` (**`18.0%`** of oracle `+₹1,27,018`) |
| 3 | Planner acceptance of events | ≥ 70% | Demo UI clicks only | **NOT MEASURABLE** | Real UI clicks only, labelled `demo data`; needs a live pilot |
| 4 | Planning cycle time | < 1 week | `31.25s` cached demo run | **NOT MEASURABLE** | Pipeline runtime only (`90.67s` cold → `31.25s` cached); full cycle needs a pilot |
| 5 | Constraint violations in approved plans | Zero | **`0 / 50` scenarios** | **PASS** | Independent 8-rule checker + HMAC approval blocked if violations > 0 |

---

## 3. System Architecture & Workflows

### Multi-Agent LangGraph Workflow
LLMs handle **only unstructured language**. Every number, forecast, ROI, optimization solve, and constraint check is computed by deterministic Python tools.

```mermaid
flowchart LR
    U["Planner Request"] --> O["1. Orchestrator<br/>(LLM: Parse ScenarioSpec)"]
    O -->|"Ambiguous or unsupported Q"| H["Halt & Ask User"]
    O -->|"Confirmed spec"| D["2. Data Agent<br/>(Read-only SQL + Freshness)"]
    D --> F["3. Forecast Agent<br/>(3 Retailers in Parallel<br/>+ Snapshot Cache)"]
    F --> OPT["4. Optimization Agent<br/>(OR-Tools MIP<br/>+ Guarded Bonus)"]
    OPT --> C["5. Constraint Agent<br/>(8 Independent Rules<br/>Veto Power)"]
    C -->|"Violation (max 3 rounds)"| OPT
    C -->|"0 violations or cap hit"| I["6. Insights Agent<br/>(RAG: Reviews + Overrides)"]
    I --> N["7. Narrative Agent<br/>(Placeholders + Pitch Allowlist)"]
    N --> G["HUMAN GATE<br/>(Manager HMAC Token<br/>+ 0 Violations)"]
    G --> W["Write-back Tool<br/>(Idempotent Mock TPM)"]
```

### Approval & Idempotent Write-Back Sequence

```mermaid
sequenceDiagram
    participant P as Planner (UI)
    participant API as FastAPI Server
    participant M as Category Manager
    participant DB as SQLite State & Audit

    P->>API: POST /api/plan/parse
    API-->>P: Editable ScenarioSpec + assumptions (no optimizer run)
    P->>API: POST /api/plan/run (after confirm)
    API->>DB: Save ScenarioState, plan_hash (integer paise), trace
    P->>API: POST /api/plan/approve (X-User-Role: planner)
    API-->>P: HTTP 403 Forbidden
    M->>API: POST /api/plan/approve (X-User-Role: manager)
    API->>API: Verify 0 violations + sign HMAC token over plan_hash
    API->>DB: Log approval audit
    M->>API: POST /api/plan/writeback
    API->>DB: INSERT UNIQUE(idempotency_key=plan_hash) -> WRITTEN
    M->>API: POST /api/plan/writeback (duplicate replay)
    API-->>M: ALREADY_WRITTEN (1 row total)
```

### Two-Stage ML & Optimization Pipeline

```mermaid
flowchart TD
    S["208-Week POS + Shipments + Holidays"] --> B["Stage 1: LightGBM Poisson Baseline<br/>(Clean weeks only; promo + 2 dip weeks blanked in lags)"]
    B --> OOF["Expanding Rolling-Origin OOF Predictions<br/>(4 x 13-week folds, zero leakage)"]
    OOF --> U["Stage 2: Empirical Bayes Log-Log Uplift<br/>(Global -> Category -> SKU x Retailer)"]
    U --> MC["Monte Carlo Intervals (P10 / P50 / P90)<br/>+ Dip + Sister-SKU Cannibalization"]
    MC --> MIP["OR-Tools MIP Solver<br/>max sum((mean - lambda * std) * x)<br/>Guarded New-Flavour Bonus (base_score > 0 only)"]
    MIP --> CHK["Independent 8-Rule Checker<br/>(AST-isolated from optimizer)"]
```

---

## 4. Detailed Solution & Visual Results

### 4.1 Forecasting Accuracy & Causal Check
![Promo-Week WAPE Comparison](eval/ppt_charts/wape_comparison.png)

- **Baseline (`backend/ml/baseline.py`):** LightGBM Poisson objective, trained strictly on non-promo/non-dip weeks with 13/26/52-week lags blanking promo and post-promo dip weeks. Non-promo WAPE = **`5.16%`**.
- **Uplift (`backend/ml/uplift.py`):** Closed-form NumPy empirical Bayes hierarchical log-log model pooling sparse SKUs toward their category mean. Estimated vs true own-price elasticity: **`r = 0.930`**, MAE **`0.166`**.
- **Causal sanity check:** 10% unpromoted holdout stores enable Difference-in-Differences (**`0.6069`** vs model **`0.6586`**).
- **Optimism diagnosis:** `docs/PHASE4_DIAGNOSIS.md` documents why predicted profit runs high (~85% bias from lack of trend extrapolation + ridge shrinkage, ~15% winner's curse). A failed single trend fix (`WAPE 5.84% → 10.23%`) was honestly reverted.

![Elasticity vs Ground Truth](eval/phase3_elasticity_vs_truth.png)

![Uplift Calibration Plot](eval/phase3_calibration_plot.png)

### 4.2 Optimizer Profit vs. Benchmarks & Oracle (Y4-Q4)
![Profit Comparison](eval/ppt_charts/profit_comparison.png)

| Plan (Y4-Q4) | Events | True Trade Spend | Model Net Profit | True Net Profit |
|---|---:|---:|---:|---:|
| Last year actual | 190 | ₹49,43,199 | — | **−₹15,49,805** |
| Rules baseline (accept pos. LY ROI) | 97 | ₹22,83,003 | — | **−₹4,35,823** |
| No promotions | 0 | ₹0 | ₹0 | **₹0** |
| **Our optimizer (capped, unprioritized)** | 87 | ₹14,64,836 | +₹4,30,450 | **+₹22,833** (`18.0%` of oracle) |
| **Demo plan — BEFORE bonus guard** | 118 | ₹17,41,776 | +₹3,68,141 | **−₹99,998** |
| **Demo plan — AFTER bonus guard** | 86 | ₹14,42,177 | +₹4,10,511 | **+₹65.65** |
| Perfect-knowledge oracle *(eval/ only)* | 46 | ₹9,37,870 | — | **+₹1,27,018** |

![Demo Plan Before vs After Bonus Guard](eval/ppt_charts/demo_before_after.png)

- **Key fix caught in UI review:** The soft `+₹5,000` new-flavour bonus previously pushed loss-making events (like `SKU-005` at `ROI −41%`) into the plan. Guarding it so it applies **only when `mean − λ·std > 0`** reduced events `118 → 86`, cut new-flavour model cost `₹54,709 → ₹2,916`, and moved true net profit **`−₹99,998 → +₹65.65`**.
- **Cross-process determinism:** Replaced Python's randomized `hash()` with `hashlib.sha256` in `backend/opt/candidates.py` (verified across different `PYTHONHASHSEED` values).

### 4.3 GenAI — Four Uses Evaluated on Live Gemini
![Live Gemini GenAI Evaluation Scores](eval/ppt_charts/genai_scores.png)

| Use Case | Guardrail | Live Gemini Score | Model |
|---|---|---|---|
| **Contract PDF extraction** | Fixed JSON schema + source quotes + human `verified=False` gate | **F1 = `1.0000`** (50 PDFs) | `gemini-3.1-flash-lite` |
| **Past-event RAG** | Hybrid embeddings + BM25; cite `REV-ID` or abstain | **Recall@5 = `1.00`, Abstention = `1.00`** | `gemini-embedding-001` |
| **Intent → `ScenarioSpec`** | Validated Pydantic schema; asks back on ambiguous/unsupported req. | **100 synth: `1.00`** · AI-drafted: **`11/20`** (1st), **`9/10`** (2nd) | `gemini-3.1-flash-lite` |
| **Narrative & Retailer Pitch** | `{{placeholder}}` only + strict `RetailerPitchPayload` allowlist | **`0/6` fallbacks** (rerun), **`0` leaks** | `gemini-3.5-flash-lite` |

### 4.4 Agentic Architecture & Governance
![LangGraph Agent Workflow](eval/ppt_charts/agent_workflow.png)

- **5-Screen Calm Web App** (`frontend/`): **Plan** (edit-before-confirm) · **Calendar** (ROI-shaded grid, P10–P90, pure-Python rationale, all 8 rule badges) · **Approve** (allowlisted Retailer Pitch tab, manager-only approval, idempotent write-back) · **Contracts** (PDF upload + quote review + verify) · **Quality** (all 5 case metrics loaded from JSON reports, SKU calibration table, GenAI evals, monitoring & cost).
- **Header Controls:** always-visible **`synthetic data`** badge, server-enforced **`Planner` | `Category Manager`** role switch, and **`LLM: Mock` | `Gemini Live`** toggle (API key never leaves the server).
- **Adversarial tests (`tests/test_phase9_adversarial.py`):** 9/9 passed covering forged/expired/missing tokens, post-approval tampering, non-manager HTTP `403`, open-violation approval blocks, AST isolation of `constraints.py`, PDF prompt injection, zero `data/ground_truth/` reads in `backend/`/`tests/`, hallucinated narrative rejection, `RetailerPitchPayload` extra-field blocking, and replay idempotency.

---

## 5. Built Prototype vs. Design Only (Production)

| Layer | Built in This Prototype | Design Only (Production — see `docs/DEPLOYMENT.md`) |
|---|---|---|
| Data | 208-week synthetic SQLite + CSV generator | Databricks / Snowflake lakehouse & feature store, weekly refresh |
| Models | LightGBM + EB log-log + snapshot disk cache (`90.67s → 31.25s`) | MLflow registry, weekly batch baseline + autoscaled real-time uplift |
| Agents & Tools | LangGraph + SQLite audit + mock TPM | Kubernetes + least-privilege MCP servers (SQL, Models, Solver, TPM) |
| LLMs | Single gateway (cache, retry, fallback, cost log, Mock/Gemini toggle) | Enterprise LLM gateway (routing, semantic cache, rate limits, PII filter) |
| Security | HMAC approval token, `X-User-Role` server gate, `SHADOW_MODE=true` | Corporate SSO, retailer-scoped RBAC, cloud secrets vault |
| Release & Rollout | 50-scenario `eval/gate.py` (`29.54s`), Docker Compose | Q1 shadow → Q2 assisted (1 retailer × 1 category) → scale; monthly retrain |

---

## 6. Quick Start

### Local (Offline Mock Mode — zero API calls)
```powershell
# 1. Install dependencies (Python 3.12 + Node.js)
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
npm.cmd --prefix frontend install

# 2. Generate 208-week synthetic data (first run only)
.venv\Scripts\python.exe -m backend.data.generator

# 3. Run tests & 50-scenario release gate
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m eval.gate

# 4. Launch app (2 terminals)
.venv\Scripts\python.exe -m uvicorn backend.api.main:app --reload --port 8000
npm.cmd --prefix frontend run dev
```
Open `http://127.0.0.1:5173/`. Optionally create `.env` (git-ignored) with `GEMINI_API_KEY=...` to enable the **`Gemini Live`** header button.

### Docker Compose
```powershell
docker compose up --build
```
Starts cleanly with `LLM_PROVIDER=mock` and `SHADOW_MODE=true`.

---

## 7. Deploying Online (Vercel + Backend Container)

**Can you deploy the whole app on Vercel?**
- **Frontend (`frontend/`):** **Yes!** Vercel is ideal for Vite/React builds.
- **Backend (`backend/api/main.py`):** **No — do not put the Python backend on Vercel Serverless.**
  1. Vercel serverless functions have a read-only/ephemeral filesystem, so SQLite (`agent_state.db`), `model_cache/`, and logs will fail or reset.
  2. `lightgbm` + `ortools` + `pandas` + `langgraph` exceed Vercel's 250 MB serverless bundle limit.
  3. Cold/cached LangGraph runs (~31s) risk serverless timeouts.

**Recommended Split:**
1. **Backend** → **Render**, **Railway**, or **Fly.io** using `Dockerfile.backend` with a **persistent disk** mounted at `/app/data` and `/app/logs` (run `python -m backend.data.generator` once on startup if `/app/data/generated/promo_planner.db` is missing, since `data/generated/` is git-ignored!).
2. **Frontend** → **Vercel** (set Root Directory = `frontend`, Build Command = `npm run build`, Output = `dist`, and proxy `/api/*` to your backend URL via `vercel.json`).

**Deployment Precautions:**
- Set `GEMINI_API_KEY` and a strong random `APPROVAL_SECRET` as **server env vars** (never `VITE_*`, never in Git).
- Rotate any API key that was ever pasted in chat.
- Keep `LLM_PROVIDER=mock` and `SHADOW_MODE=true` by default on public URLs so visitors don't burn API quota.
- Restrict CORS `allow_origins` in `backend/api/main.py` to your Vercel domain.
- Remember the header role switch is for **demo purposes only** — do not upload real company data without real SSO/auth.

---

## 8. Repository Structure & Key Docs
- `backend/` — `core/` (`money.py`, `constraints.py`), `data/`, `ml/`, `opt/` (`candidates.py`, `solver.py`, `model_cache.py`), `llm/`, `agents/`, `api/`
- `frontend/` — React 19 + Vite + TypeScript + Tailwind + Recharts (5 screens)
- `eval/` — `gate.py` (50 scenarios), ground-truth & oracle evals, live Gemini evals, `build_ppt.py`
- `tests/` — offline pytest suites (unit, integration, API, Phase 9 adversarial attack tests)
- `Promo_Planner_Case_Study_1.pptx` — 16-slide presentation with charts, workflows & Q&A
- `docs/` — [`SPEC.md`](docs/SPEC.md) · [`case_study_1.md`](docs/case_study_1.md) · [`TRACEABILITY.md`](docs/TRACEABILITY.md) · [`AGENT_GRAPH.md`](docs/AGENT_GRAPH.md) · [`PHASE4_DIAGNOSIS.md`](docs/PHASE4_DIAGNOSIS.md) · [`PHASE5_NOTES.md`](docs/PHASE5_NOTES.md) · [`DEPLOYMENT.md`](docs/DEPLOYMENT.md) · [`PHASE9_AUDIT_AND_DEMO.md`](docs/PHASE9_AUDIT_AND_DEMO.md)

## 9. Honest Limitations & Interview Rubric Self-Audit
- **Rubric self-score:** **`3.58 / 4.0`** (Problem `3.5`, Logic `4.0`, ML `3.0`, GenAI `3.5`, Agentic `4.0`, Deployment `3.5`).
- **Biggest limitation:** Profit forecast optimism (`+₹4.11L` model vs `+₹65.65` true on the guarded new-flavour demo plan). Next step: full LightGBM de-trending redesign + controlled store tests before committing real trade spend.
