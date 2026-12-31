# Specification: Promo Planner

## 1. Goal and users
- Decision: which promotion (SKU, retailer, week, depth, mechanic) to run next quarter.
- Owner: category manager (approves). Planner (builds scenarios, overrides events).
- Today: 3 to 4 week cycle in spreadsheets, no consistent ROI, cannibalization and post-promo dip ignored, retailer terms broken and caught late.

### Success metrics
| Metric | Target | How the prototype measures it |
|---|---|---|
| WAPE on promo weeks | Beats planner estimate by 15+ points | Rolling-origin backtest against simulated planner |
| Incremental gross profit vs last year's plan | Positive at equal spend | Model estimate and simulator ground truth, both reported |
| Planner acceptance of recommended events | 70% or more | Real UI accept/override clicks only, labelled as demo data (real value needs a pilot) |
| Planning cycle time | Under 1 week | Pipeline runtime only, explicitly labelled as such (full cycle needs a pilot) |
| Constraint violations in approved plans | Zero | Independent checker plus blocked approval |

## 2. Stack
- Backend: Python, FastAPI, pandas, NumPy, LightGBM, OR-Tools, LangGraph, Pydantic, SQLite.
- GenAI: pluggable LLM provider via `LLM_PROVIDER=groq`, `gemini`, or `mock` (offline). Provider SDK and exact model IDs are verified against current official documentation before Phase 5 (if Groq is selected and lacks an embedding endpoint, `rank-bm25` or an optional embedding provider will be confirmed before Phase 5). PDF: `reportlab` to create, `pypdf` to read. Offline retrieval fallback: `rank-bm25`.
- Frontend: React, Vite, TypeScript, Tailwind, Recharts.
- Model config lives in `.env`:
  - `LLM_PROVIDER=groq`, `gemini`, or `mock`
  - Provider API key (e.g., `GROQ_API_KEY` or `GEMINI_API_KEY`)
  - `LLM_MODEL_SMALL` (intent, extraction — exact ID verified before Phase 5)
  - `LLM_MODEL_MAIN` (narrative — exact ID verified before Phase 5)
  - `LLM_EMBED_MODEL` (optional; exact ID verified before Phase 5)
- `backend/llm/client.py` is the only place that calls an LLM. It does: disk cache by request hash, retry with backoff on rate limits, fallback from main to small model, token, latency and cost logging, and a deterministic mock.

## 3. Folder layout
```
backend/
  core/      config, schemas, money.py (ROI maths), constraints.py
  data/      generator.py, store.py
  ml/        baseline.py, uplift.py, intervals.py, backtest.py, retrain.py
  opt/       candidates.py, solver.py, rules_baseline.py
  llm/       client.py, contracts.py, rag.py, intent.py, narrative.py
  agents/    graph.py, state.py, permissions.py, nodes/
  api/       main.py, auth.py, writeback.py
  tools_mcp/ (optional)
frontend/
eval/        gate.py, scenarios/, genai/   (anything reading data/ground_truth/ lives here)
data/        generated/, ground_truth/, contracts/, reviews/
tests/       (unit/integration tests; never reads data/ground_truth/)
docs/
config.yaml
```

## 4. Synthetic data (no real data is given)
Prototype scale is set in `config.yaml`: 40 SKUs, 3 retailers, 10 stores each, 208 weeks. The case describes 400 SKUs and about 1,200 stores; the code must not assume the small size (verified with a tiny-config scale test, e.g., 6 SKUs / 2 retailers / 4 stores).

Tables:
- `sales_weekly`: week, retailer, store, sku, units, price, regular_price, mechanic, depth, display, feature, competitor_price
- `shipments`: week, retailer, sku, units (used for data freshness and sanity checks against POS sell-out)
- `products`: sku, name, category, brand, pack, unit_cost, wholesale_price, substitute_group
- `stores`, `holidays` (Indian holiday calendar), `events_history`
- `planner_forecast`: the planner's estimate per past event (based on last year's lift plus realistic noise)
- `data/contracts/*.pdf`, `data/reviews/*.md` (post-event reviews and planner notes, consistent with the sales data)

The generator must plant these effects and save the true values in `data/ground_truth/`:
- own-price elasticity that differs by SKU
- display, feature and mechanic effects
- cannibalization inside substitute groups
- post-promo dip in the 2 weeks after an event (pantry loading)
- seasonality, holidays, competitor price effect, noise
- confounding: promotions are more likely in high-demand weeks
- 10% holdout stores that are never promoted

Anything that reads `data/ground_truth/` (including checks that planted effects are visible) lives in `eval/`, never in `tests/`.

## 5. Decision maths (`core/money.py`, unit tested)
For one event: P = regular shelf price, W = wholesale price, C = unit cost, d = depth, s = share of the discount funded by the manufacturer (from the contract), m = W - C, f = s * d * P, b = baseline units, u = promo units.

- incremental_volume = u - b
- incremental_gross_profit (IGP) = (u - b) * (m - f) - margin lost on substitute SKUs (cannibalization)
- promo_cost = b * f + display and feature fees + post-promo dip units * m
- net_profit = IGP - promo_cost
- ROI = (IGP - promo_cost) / promo_cost (`None` when `promo_cost <= 0`)
- trade_spend (used for budget) = u * f + fees (actual cash/credit paid to the retailer; distinct from economic `promo_cost`, which includes baseline subsidy and post-promo dip)

Worked test case: m=8, f=2, b=1000, u=1600, fees=500, dip=150, no cannibalization gives IGP=3600, promo_cost=3700, net=-100.

## 6. Constraints (`core/constraints.py`)
Input: a plan plus verified rules. Output: list of {rule_id, event_ids, message}; empty list means pass.
- Budget (trade spend) per retailer per quarter
- Slot limit: maximum events per retailer per week
- Maximum events per SKU per quarter
- Minimum gap in weeks between events on the same SKU
- Allowed depth bands
- Retailer margin floor: (P*(1-d) - W + f) / (P*(1-d)) >= floor
- No overlapping promotions on close substitutes
- Contract blackout weeks

The case does not say how the margin floor is computed; the formula above is our stated assumption.

## 7. Rules baseline (`opt/rules_baseline.py`)
Repeat last year's same-quarter events with positive post-event ROI, drop negative ones, apply all constraints greedily by ROI. Report its profit and what share of last year's events the rules alone accept or reject. ML plus optimizer must be compared against this.

## 8. ML
### 8.1 Baseline demand
- LightGBM at SKU, store, week level (Tweedie or Poisson objective).
- Train only on weeks that are neither promo nor within 2 weeks after a promo.
- Features: week of year, holiday, days to holiday, regular price, SKU, category, retailer, store, lags at 13, 26 and 52 weeks and rolling means ending 13 weeks before (the plan is made a quarter ahead). Promo weeks and the 2 post-promo dip weeks are blanked before building lags.
- Produce out-of-fold predictions using expanding time-series folds (never random K-fold) for training the uplift model.

### 8.2 Promo uplift (empirical Bayes hierarchical log-log)
- Data: retailer, SKU, week totals over non-holdout stores, promo and non-promo weeks.
- Target: log(actual + 1) - log(baseline + 1).
- Features: log(price / regular_price), display, feature, mechanic, substitute price ratio (cannibalization), 1-week lead (kept as a sanity check; expected near 0 since only post-promo dip is planted), 2 lag weeks (dip), competitor price ratio.
- Partial pooling: category level, then SKU and retailer. Sparse SKUs shrink toward the category. Closed-form Gaussian posterior in NumPy, returning mean and covariance.
- Sanity checks: own elasticity negative and in a believable range, dip coefficients not positive; list violations for the category team.

### 8.3 Intervals
Monte Carlo: sample coefficients from the posterior and resample baseline backtest residuals. Report P10, P50, P90 for units, IGP and ROI.

### 8.4 Validation
- Rolling-origin backtest, at least 4 folds of 13 weeks.
- WAPE = sum|actual - forecast| / sum(actual), separately for promo and non-promo weeks; compare with planner estimate and seasonal naive.
- Interval coverage (about 80% of actuals inside P10 to P90).
- Uplift calibration plot: predicted vs actual lift per past event, plus a SKU-level calibration table (predicted vs actual lift and interval coverage per SKU) to surface overconfident SKUs.
- Causal check: compare model lift with treated vs holdout store difference-in-differences.
- Test for leakage: assert no feature uses data after the forecast origin.
- Any comparison against `data/ground_truth/` (such as estimated vs true elasticity) lives in `eval/`, not `tests/`.

## 9. Optimizer (`opt/solver.py`)
- Candidates per retailer: SKU x week (13) x allowed depth x support (none, display, feature). Filter margin floor, depth bands and blackouts before solving. Candidate scoring explicitly applies the cross-SKU cannibalization effect to sister SKUs in the same substitute group.
- One binary variable per candidate.
- Objective: maximize sum of (mean net_profit - lambda * std) * x. The penalty stops the solver from trusting uncertain SKUs too much; lambda is in config.
- Constraints: budget, one candidate per SKU per week, slot limit, events per SKU, minimum gap, substitute overlap.
- Time limit and a clear message if infeasible.
- Additivity check: compare the solver's summed event profit against joint simulation of the whole calendar, flagging overlapping post-promo dips when `min_gap < 3`.

Optimize and check loop: solve, run the independent checker, add the violated rule as a constraint (with a no-good cut as fallback), re-solve. Maximum 3 rounds (no claim of guaranteed convergence), then return the plan with open violations listed.
A demo switch `inject_fault` removes one constraint from the solver so the checker can be seen catching it.

## 10. GenAI (four uses, each with an evaluation)
| Use | Design | Evaluation |
|---|---|---|
| Contract extraction | PDF text to fixed JSON schema: budget, slot limit, margin floor, funding share, allowed depths, fees, blackout weeks, max events, min gap. Each field stores a source quote. A human verifies on screen; only verified values reach the rule engine. | Field-level F1 on 50 generated contracts with known answers and varied wording |
| Lessons from past events | RAG over reviews and notes; every claim cites a review ID; say "no evidence found" otherwise | Recall@5 on 30 labelled questions; citation accuracy |
| Planner intent to scenario | Structured output to `ScenarioSpec` (retailers, quarter, budget change, priorities, weeks to avoid, depth cap, excluded SKUs), validated; ask when ambiguous | Exact match on 100 written intents |
| Plan narrative and retailer pitch | Text generated around placeholders such as {{evt_3.roi}} filled by code. SKU codes, weeks, quarters and review IDs are allowed only if they match this plan's facts or the retrieved reviews; other numbers and quantity words must come from placeholders ("one" as ordinary English is fine). Retry once, then use a template | Groundedness check: 100% of numbers traceable |

The planner-facing summary and the retailer pitch are separate. `RetailerPitchPayload` is an allowlist Pydantic schema containing only: SKU, week, mechanic, depth, shelf price, forecast units, and funding per unit. Unit test that no other fields (such as manufacturer cost, wholesale price, margin, net profit or internal ROI) are passed to or leak into the retailer pitch.

## 11. Agentic system (LangGraph)
Shared state `ScenarioState` (Pydantic, saved to SQLite): spec, data snapshot ID, candidate and plan references, violations, loop count, insights, narrative, approval, trace. Agents read and write this, not chat history.

| Agent | Job | Allowed tools | Uses LLM |
|---|---|---|---|
| Orchestrator | Parse request, plan steps, route, assemble | sub-agents only, no data or write tools | yes |
| Data | Features, freshness check | read-only SQL | no |
| Forecast | Baseline and uplift for candidates; 3 retailers in parallel | model tools | no |
| Optimization | Build and solve, rerun scenarios | solver | no |
| Constraint | Validate and veto | rule engine, verified contracts (read) | no |
| Insights | Flag risks with evidence | RAG (read) | yes |
| Narrative | Summary and pitch | finished tool outputs only | yes |
| Write-back (a tool, not an agent) | Push approved plan | mock TPM API | no |

- `agents/permissions.py` enforces the allowed-tool list in code; a test proves a forbidden call raises.
- Human gate: graph interrupts before write-back.
- Approval token: HMAC over canonical JSON `plan_hash` (sorted keys, monetary amounts rounded to integer paise), approver and expiry. Any edit changes the hash and voids it.
- Idempotency key = `plan_hash`, enforced with a `UNIQUE` constraint in SQLite; sending twice creates one record.
- Overrides are stored with a reason code and free text and shown by the Insights agent next time. `ml/retrain.py` learns sales from actuals; override reasons feed it as flags for new features or rules, never as sales targets.
- Every tool call goes to an audit table: who, tool, input hash, result status, latency, model version.

## 12. Web app (5 screens)
1. Plan: type an intent, review the parsed scenario, run, watch the agent trace.
2. Calendar (the main screen): grid of SKU rows by 13 weeks for one retailer, events as blocks shaded by ROI, violations outlined in red. Click an event for forecast with interval, ROI breakdown, rationale, cited evidence, pass or fail per rule. Accept, edit or reject with a reason. Edits re-run the checker.
3. Approve: summary against last year's plan and rules baseline at equal spend, open violations, approve (manager role only), write back.
4. Contracts: upload, extracted fields beside source quotes, verify.
5. Quality: metrics against targets (acceptance rate from real clicks only, labelled as demo data; cycle time labelled as pipeline runtime only), backtest charts, SKU-level calibration table, GenAI evaluations, monitoring (forecast drift, data freshness, tool errors, loops, latency and cost per plan, acceptance and override rates).

Design: a calm planner's tool. White background, dark ink text, thin grid lines, one accent for actions, red only for violations, amber only for warnings. One clear sans-serif with tabular numbers. Rupee amounts. Plain words, no decorative cards or animation. Always show "synthetic data" in the header.

Login is a simple role switch (planner or manager), enforced on the server. Real SSO is design only.

## 13. Deployment
Build: `eval/gate.py` runs 50 planning scenarios and fails on any violation, plan worse than last year at equal spend, metric below target or ungrounded number. Add a Dockerfile, docker compose, model version logging, audit log, and a shadow-mode flag that disables write-back.

Design only (document in `docs/DEPLOYMENT.md`): Databricks or Snowflake lakehouse and feature store with weekly refresh; MLflow registry; weekly batch baseline scoring and real-time uplift endpoint; containers on Kubernetes; MCP servers for SQL, models, solver and TPM; LLM gateway with routing, caching and rate limits (frontier model for orchestrator and narrative, small model for extraction); SSO, role access per retailer, secrets vault; rollout of 1 quarter shadow, then 1 retailer and 1 category assisted, then scale; monthly retraining from actuals and overrides; rollback to the previous model and to the rules baseline.

## 14. Phases
1. Scaffold, data generator (208 weeks, `shipments` sanity checks, ground-truth checks in `eval/`)
2. Decision maths, constraints, rules baseline
3. ML and backtest (expanding folds, dip-week lag blanking, SKU calibration table; ground-truth checks in `eval/`)
4. Optimizer and check loop (cannibalization scoring, additivity check, rule constraints + no-good fallback, scale test)
5. GenAI and evaluations (verify LLM provider SDK and model IDs — Groq or Gemini — against current official docs first)
6. Agent graph, permissions, approval, write-back, `ml/retrain.py`
7. API and web app
8. Release gate, monitoring, Docker, deployment document
9. Audit: traceability, attack tests, demo script
