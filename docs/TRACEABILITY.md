# Requirement Traceability Matrix — Promo Planner

Maps every requirement from [`docs/case_study_1.md`](case_study_1.md) and [`docs/SPEC.md`](SPEC.md) to code, test, or `"design only"`.

## 1. Problem & Success Metrics
| Requirement | Status | Code / Artifact | Verification / Honest Result |
|---|---|---|---|
| Weekly POS, shipments, promo history, competitor prices, holidays, contracts, reviews | Built (synthetic) | `backend/data/generator.py`, `documents.py`, `store.py` | `tests/test_data_phase1.py`, `eval/check_planted_effects.py` |
| Calendar per retailer with forecast interval, ROI, rationale, constraint check | Built | `backend/opt/candidates.py`, `solver.py`, `backend/api/main.py`, `frontend/src/screens/CalendarScreen.tsx` | `tests/test_phase4_optimizer.py`, `tests/test_phase7_api.py` |
| Metric 1: Promo-week WAPE beats planner by 15+ pts | Built (**PASS**) | `backend/ml/backtest.py`, `eval/eval_phase3_ml.py` | **`+20.95 pts`** (`5.84%` vs `26.79%`, 4-fold rolling origin) |
| Metric 2: Incremental gross profit vs last year at equal spend | Built (**NOT MET / CAPPED**) | `eval/eval_phase4_optimizer.py`, `eval/eval_oracle_benchmark.py` | Capped spend (`₹14.75L` vs LY `₹49.43L`); true IGP delta `−₹7,59,520`; true net profit **`+₹20,700`** vs LY `−₹15,49,805` (**`16.3%`** of oracle `+₹1,27,018`) |
| Metric 3: Planner acceptance ≥ 70% | Not measurable (needs pilot) | `backend/api/main.py` (`/api/quality`), `frontend/src/screens/QualityScreen.tsx` | Counts real UI clicks only, labelled `demo data — real UI clicks only` |
| Metric 4: Planning cycle time < 1 week | Not measurable (needs pilot) | `backend/api/main.py` (`/api/quality`), `eval/gate.py` | Labelled `pipeline runtime only` (31.25s cached demo run; 29.54s 50-scenario gate) |
| Metric 5: Zero constraint violations in approved plans | Built (**PASS**) | `backend/core/constraints.py`, `backend/agents/approval.py`, `backend/api/main.py` | `0` violations across `eval/gate.py` (50 scenarios); `tests/test_phase9_adversarial.py` |

## 2. Decision Logic & Rules Baseline
| Requirement | Status | Code | Test |
|---|---|---|---|
| ROI maths with baseline subsidy, fees, dip, cannibalization (`ROI=None` if `promo_cost<=0`) | Built | `backend/core/money.py` | `tests/test_phase2_logic.py` (worked case `net=-100`) |
| Trade spend separated from economic promo cost | Built | `backend/core/money.py`, `constraints.py` | `tests/test_phase2_logic.py` |
| 8 deterministic contract rules (never LLM) | Built | `backend/core/constraints.py` | `tests/test_phase2_logic.py`, `tests/test_phase7_api.py` |
| Independent checker never imports optimizer | Built | `backend/core/constraints.py` | `tests/test_phase2_logic.py`, `tests/test_phase9_adversarial.py` (AST check) |
| Rules baseline (accept positive LY ROI, greedy constraints) | Built | `backend/opt/rules_baseline.py`, `eval/eval_rules_baseline.py` | 97/190 LY events kept (`51.1%`), true net profit `−₹4,35,823` |

## 3. ML & Optimization
| Requirement | Status | Code | Test / Result |
|---|---|---|---|
| LightGBM baseline (promo + 2 dip weeks excluded & blanked in lags) | Built | `backend/ml/baseline.py` | `tests/test_phase3_ml.py` |
| Empirical Bayes hierarchical log-log uplift (Global → Category → SKU×Retailer) | Built | `backend/ml/uplift.py` | `tests/test_phase3_ml.py`, `eval/eval_phase3_ml.py` (`r=0.930`) |
| Monte Carlo P10/P50/P90 intervals | Built | `backend/ml/intervals.py` | `79.9%` all / `83.8%` promo coverage |
| Rolling-origin expanding backtests (4×13w, no leakage) | Built | `backend/ml/backtest.py` | `tests/test_phase3_ml.py` |
| Holdout-store causal check (DiD) | Built | `eval/eval_phase3_ml.py` | DiD `0.6069` vs model `0.6586` |
| SKU-level calibration table | Built | `eval/eval_phase3_ml.py`, `QualityScreen.tsx` | Top overpredicted SKU flagged (`SKU-016`: `+11.47%`) |
| OR-Tools MIP with cannibalization, risk penalty `lambda`, additivity check | Built | `backend/opt/candidates.py`, `solver.py` | `tests/test_phase4_optimizer.py` |
| Stable cross-process candidate seed (`hashlib.sha256`) | Built | `backend/opt/candidates.py` | `test_candidate_seed_is_deterministic_across_hash_seeds` |
| Guarded new-flavour priority bonus (`base_score > 0` only) | Built | `backend/opt/candidates.py`, `solver.py` | `test_priority_bonus_never_adds_loss_making_event` |
| 3-round optimize ↔ check loop with `inject_fault` demo | Built | `backend/opt/solver.py`, `backend/agents/graph.py` | `tests/test_phase4_optimizer.py`, `tests/test_phase6_agents.py` |
| Weekly-style snapshot forecast cache (zero pickle) | Built | `backend/opt/model_cache.py`, `backend/agents/graph.py` | `tests/test_phase8_release.py` (`90.67s → 31.25s`) |
| Full trend de-trending redesign in LightGBM | Future work | Documented in `docs/PHASE4_DIAGNOSIS.md` | Failed single-fix attempt reverted honestly |

## 4. GenAI (4 Uses + Live Gemini Evaluations)
| Requirement | Status | Code | Live Gemini Score / Guardrail |
|---|---|---|---|
| Single LLM gateway (cache, retry, fallback, cost log, mock, no temp/top_p/top_k) | Built | `backend/llm/client.py` | Offline mock works; live Gemini verified |
| 1. Contract PDF extraction to JSON + source quotes + human verify | Built | `backend/llm/contracts.py` | F1 **`1.0000`** on 50 PDFs (`eval/genai/live_eval_report.json`); unverified never enters solver |
| 2. RAG over post-event reviews + overrides with citations & abstention | Built | `backend/llm/rag.py` | Recall@5 **`1.00`**, abstention **`1.00`** (`eval/genai/live_eval_report.json`) |
| 3. Planner intent to validated `ScenarioSpec` | Built | `backend/llm/intent.py` | 100 synthetic **`1.00`**; 20 AI-drafted **`11/20`** (1st); 10 AI-drafted **`9/10`** (2nd) |
| 4. Placeholder-grounded narrative + separate `RetailerPitchPayload` allowlist | Built | `backend/llm/narrative.py` | `0/6` fallbacks on rerun (`live_narrative_rerun.json`); `0` internal leaks (`tests/test_phase9_adversarial.py`) |

## 5. Agentic System
| Requirement | Status | Code | Test |
|---|---|---|---|
| LangGraph orchestrator + 7 specialized nodes + shared `ScenarioState` in SQLite | Built | `backend/agents/graph.py`, `state.py`, `docs/AGENT_GRAPH.md` | `tests/test_phase6_agents.py` |
| Parallel 3-retailer forecasting (`ThreadPoolExecutor`) | Built | `backend/agents/graph.py` | `tests/test_phase6_agents.py` |
| Split `optimization_agent` ↔ `constraint_agent` (3-round loop) | Built | `backend/agents/graph.py` | `test_inject_fault_loops_between_optimization_and_constraint_nodes` |
| Least-privilege tool enforcement | Built | `backend/agents/permissions.py` | `test_forbidden_tool_call_raises_and_audits` |
| Human gate interrupt + HMAC canonical-paise approval token | Built | `backend/agents/approval.py` | `tests/test_phase6_agents.py`, `tests/test_phase9_adversarial.py` |
| Idempotent mock TPM write-back (`UNIQUE` key in SQLite) | Built | `backend/agents/approval.py`, `state.py` | `test_attack_duplicate_writeback_creates_only_one_record` |
| Override logging feeding RAG + retraining flag interface | Built | `backend/agents/state.py`, `backend/ml/retrain.py` | `tests/test_phase6_agents.py` |
| Prompt injection treated as untrusted data | Built | `backend/llm/contracts.py`, `permissions.py` | `test_attack_pdf_prompt_injection_stays_untrusted_data` |
| No `data/ground_truth/` reads in `backend/` or `tests/` | Built | Enforced across codebase | `test_attack_no_ground_truth_reads_in_models_agents_or_tests` |

## 6. Web App & Deployment
| Requirement | Status | Code / Artifact |
|---|---|---|
| 5 calm screens (Plan, Calendar, Approve, Contracts, Quality) + `synthetic data` badge | Built | `frontend/src/screens/*.tsx`, `App.tsx` |
| Server-enforced role switch (`planner` vs `manager`) | Built | `backend/api/main.py` (`X-User-Role` → HTTP `403`) |
| Header `LLM: Mock` / `Gemini Live` runtime toggle (key stays on server) | Built | `backend/api/main.py` (`/api/llm/provider`), `App.tsx` |
| 50-scenario release gate | Built | `eval/gate.py` (`29.54s`, `0` violations, honest statuses) |
| Shadow mode disabling write-back | Built | `SHADOW_MODE=true` → `BLOCKED_SHADOW_MODE` (`tests/test_phase8_release.py`) |
| Dockerfiles + Compose + README + Deployment guide | Built | `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `README.md`, `docs/DEPLOYMENT.md` |
| Lakehouse (Databricks/Snowflake), feature store, MLflow registry | Design only | `docs/DEPLOYMENT.md` |
| Kubernetes, separate MCP servers, enterprise LLM gateway | Design only | `docs/DEPLOYMENT.md` |
| Corporate SSO, retailer-scoped RBAC, secrets vault | Design only | `docs/DEPLOYMENT.md` |
| 1-quarter shadow → 1-retailer/1-category assisted → scale rollout | Design only | `docs/DEPLOYMENT.md` |
| Real monthly retraining & live store A/B tests | Design only | `docs/DEPLOYMENT.md` (`backend/ml/retrain.py` interface built) |
