# Deployment Guide — Promo Planner

This document clearly separates **what is built and runnable in this prototype** from **what is design-only for production**.

## 1. Built in This Prototype

| Layer | Implementation |
|---|---|
| Backend API | FastAPI (`backend/api/main.py`) with server-enforced `X-User-Role` (`planner` vs `manager`), contract upload/verify, event overrides, and quality endpoint |
| Frontend | React 19 + Vite + TypeScript + Tailwind + Recharts (`frontend/`), 5 calm planner screens with `synthetic data` header badge |
| Forecast caching | Snapshot-keyed disk cache (`backend/opt/model_cache.py`, pure JSON + CSV + NumPy, zero pickle) mimicking weekly batch scoring |
| Containers | `Dockerfile.backend`, `Dockerfile.frontend`, and `docker-compose.yml` running offline with `LLM_PROVIDER=mock` and `SHADOW_MODE=true` by default |
| Release gate | `python -m eval.gate` runs 50 deterministic planning scenarios, checks independent constraints, bonus guard, narrative groundedness, and prints every metric vs target honestly |
| Safety & audit | SQLite audit log (`who`, `tool`, `input_hash`, `result_status`, `latency_ms`, `model_version`), HMAC-signed canonical-paise approval token, `UNIQUE` idempotent write-back table |
| Shadow mode | `SHADOW_MODE=true` disables TPM write-back completely (returns `BLOCKED_SHADOW_MODE`, zero records written) |
| Offline LLM mode | `LLM_PROVIDER=mock` runs 100% offline with zero network calls; Gemini calls are disk-cached, rate-limited, retried, and cost-logged in `logs/llm_calls.jsonl` |

### Running with Docker Compose
```powershell
docker compose up --build
```
- Backend API: `http://127.0.0.1:8000/api/health`
- Frontend UI: `http://127.0.0.1:5173/`
- To disable shadow mode locally, set `SHADOW_MODE=false` (never commit `.env` or API keys).

> **Model honesty note before rollout:** In Y4-Q4 ground-truth evaluation, the optimizer's model estimate (`+₹4.30L` unprioritized, `+₹4.11L` new-flavour demo) is far more optimistic than hidden true net profit (`+₹22,833` unprioritized = `18.0%` of oracle; `+₹65.65` new-flavour demo). Do **not** roll out directly to full production spend without controlled store tests (A/B or holdout markets) and trend/bias recalibration first.

---

## 2. Design Only (Production Architecture)

These items satisfy the case study's production blueprint and are **not** built inside the laptop prototype:

- **Data lakehouse & feature store:** Databricks or Snowflake with weekly automated POS, shipments, promo history, holiday, and syndicated competitor price ingestion + data-quality SLAs.
- **Model registry & serving:** MLflow registry tracking baseline LightGBM and hierarchical Bayesian uplift versions; weekly batch scoring job for baseline demand and a real-time autoscaled uplift endpoint for interactive planner scenarios.
- **Agent runtime & MCP:** LangGraph orchestrated in containers on Kubernetes; deterministic tools exposed as separate least-privilege MCP servers (SQL read-only, Model scoring, OR-Tools solver, TPM write-back).
- **LLM gateway:** Centralized enterprise gateway providing model routing (frontier model for orchestrator/narrative, small model for extraction/intent), semantic caching, per-team rate limits, PII redaction, and prompt-injection filtering.
- **Security & identity:** Corporate SSO (OIDC/SAML), retailer-scoped RBAC (e.g., RET-A manager cannot approve RET-B), cloud secrets vault (rotation for API keys and HMAC approval secret), immutable append-only audit sink.
- **Phased rollout:**
  1. **Quarter 1 — Shadow mode:** generate plans alongside human planners with `SHADOW_MODE=true`; measure forecast error, override reasons, and real profitability.
  2. **Quarter 2 — Assisted mode (pilot):** 1 retailer × 1 category, human-in-the-loop approval required on every plan, live store holdout test to measure causal lift vs optimism bias.
  3. **Scale:** expand to all 3 retailers and 400 SKUs only after real acceptance ≥ 70%, zero constraint violations, and verified incremental gross profit vs control.
- **Retraining & feedback loop:** monthly retraining from actual POS sell-out (`backend/ml/retrain.py` already models the interface); planner override reasons feed feature/rule review queues rather than acting as direct sales targets.
- **Rollback plan:** pin previous MLflow model version on drift/calibration breach; fall back immediately to the deterministic rules baseline (`backend/opt/rules_baseline.py`) if the ML or LLM stack degrades.
