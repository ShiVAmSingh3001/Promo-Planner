# Case study 1 (copied from the original document, for reference)

Company sizes, volumes and percentages are illustrative, set for the exercise.

## Case study 1: CPG trade promotion planning

The system proposes next quarter's promotion calendar per retailer, with forecast lift, ROI and a constraint check for every event. A category manager approves the plan before anything reaches the retailer.

### Step 1: Problem

A snacks manufacturer sells 400 SKUs through 3 retail chains and about 1,200 stores. Trade spend is about 20% of gross revenue. Planners build quarterly calendars in spreadsheets, starting from last year's plan. Post-event reviews show most promotions do not break even.

What hurts today:

- A planning cycle takes 3 to 4 weeks.

- No consistent ROI view across retailers.

- Cannibalization of sister SKUs and the post-promo dip (pantry loading) are ignored.

- Retailer terms, such as slot limits and margin floors, are broken and caught late.

Inputs: weekly POS sell-out by SKU and store, shipments, price and promo history (mechanic, depth, display, feature), competitor prices from syndicated data, holiday calendar, retailer agreements as PDFs, post-event reviews as slides and notes.

Outputs: a calendar per retailer, a forecast with an interval per event, ROI, a short rationale, and a pass or fail constraint check.

| Metric | Target |
| --- | --- |
| Forecast WAPE on promo weeks | Beats the current planner estimate by 15+ points |
| Incremental gross profit vs last year's plan | Positive at equal spend |
| Planner acceptance of recommended events | 70% or more |
| Planning cycle time | Under 1 week |
| Constraint violations in approved plans | Zero |

### Step 2: Logic

Define the decision maths before any model. Incremental volume is actual volume minus baseline volume. Promo cost includes the discount given away on baseline units, fixed fees for display and feature, and the post-promo dip.

ROI = (Incremental gross profit - Promo cost) / Promo cost

Rules baseline, used as the benchmark that ML must beat:

1. Repeat last year's events whose post-event ROI was positive.

2. Drop events with negative ROI.

3. Apply hard constraints as code: budget per retailer, maximum events per SKU per quarter, minimum gap between events on the same SKU, allowed depth bands, retailer margin floor, no overlapping promotions on close substitutes in the same store.

The constraints stay deterministic for the life of the system. No LLM ever decides whether a plan is within budget.

### Step 3: ML

1. Baseline demand forecast. Gradient-boosted trees (LightGBM) at SKU, store and week level, with lags, seasonality, holidays and regular price. Promo weeks are flagged so the baseline is not inflated by past events.

2. Promo uplift model. Predicts lift for a given mechanic, depth, display and feature. Includes cross-price features for cannibalization and lead and lag terms for the post-promo dip. A Bayesian hierarchical log-log model pools elasticity across SKUs and retailers so sparse SKUs borrow strength.

3. Optimizer. A mixed-integer program picks event x for SKU s in week w to maximize incremental gross profit under the Step 2 constraints (OR-Tools or Pyomo). It is not ML, but it is where the ML outputs turn into a decision.

Validation: rolling-origin backtests by time, WAPE reported separately for promo and non-promo weeks, uplift calibrated against post-event actuals, elasticity signs and ranges checked with the category team.

Traps to probe: leakage from future promo flags, confounding (promotions are often run when demand is already high), and price endogeneity. Holdout stores, where the business allows them, give a cleaner read of true lift.

### Step 4: GenAI

LLMs handle the unstructured parts. They never compute forecasts, ROI or constraint checks.

| Use | How | Evaluation |
| --- | --- | --- |
| Retailer agreement extraction | PDF to constraint JSON against a fixed schema, human-verified once per contract | Field-level F1 on 50 hand-labelled contracts |
| Lessons from past events | RAG over post-event reviews and planner notes, answers with citations | Recall@k on a labelled question set, citation accuracy |
| Planner intent to scenario | "Hold budget, push new flavours, avoid weeks when competitor X promotes" parsed into a validated scenario spec | Exact-match on 100 written intents |
| Plan narrative and retailer pitch | Text generated around numbers inserted from tool outputs | Every number traceable to a tool call; groundedness check |

### Step 5: Agentic system

An orchestrator-worker design. The scenario state lives in a shared JSON object, not in chat history, so every agent reads and writes the same facts.

promotion planner · orchestrator, 7 agents and tools, 1 human gate

The orchestrator fans work out to four tool-backed agents. The constraint agent sends violations back to the optimizer for up to 3 rounds. Nothing reaches the retailer system without the manager's approval.

| Agent | Job | Tools | Permissions |
| --- | --- | --- | --- |
| Orchestrator | Parses the request, plans steps, routes work, assembles the result | All sub-agents | No direct data or write access |
| Data agent | Pulls history and features, checks freshness | SQL on feature store | Read-only |
| Forecast agent | Scores baseline and uplift for every candidate event | Model endpoints | Read-only |
| Optimization agent | Builds and solves the MIP, reruns scenarios | Solver service | Read-only |
| Constraint agent | Validates the calendar against code rules and contract terms, returns violations | Rule engine, contract store | Read-only, veto power |
| Insights agent | Flags risks from past events with evidence | RAG over reviews | Read-only |
| Narrative agent | Writes the plan summary and retailer pitch | Tool outputs only | Read-only |
| Write-back tool | Pushes the approved plan to the trade promotion system | TPM API | Needs a signed human approval, idempotent |

Design choices to look for:

- Numbers come only from deterministic tools. The LLM orchestrates and explains.

- The optimize and validate loop is capped at 3 rounds, then the plan goes to the planner with open violations listed.

- Forecasts for the 3 retailers run in parallel, since they share no state.

- Long-term memory stores post-event reviews plus every planner override and its reason. Overrides feed the next retraining.

- Honest limit: data, forecast and optimize could run as a plain pipeline. Agents earn their cost on parsing intent, iterating scenarios and explaining trade-offs.

### Step 6: Deployment

| Layer | Choice |
| --- | --- |
| Data | Lakehouse (Databricks or Snowflake), feature store, weekly refresh |
| Models | MLflow registry; weekly batch scoring for baseline; real-time endpoint for scenario uplift |
| Agent runtime | LangGraph or similar in containers on Kubernetes; tools exposed as MCP servers (SQL, models, solver, TPM) |
| LLMs | Frontier model for orchestrator and narrative, small model for extraction, behind a gateway with routing, caching and rate limits |
| Security | SSO, role-based access per retailer, secrets vault, audit log of every tool call |
| Release gate | Offline suite of 50 past planning scenarios with known outcomes must pass before each release |
| Rollout | One quarter in shadow mode beside planners, then assisted mode for 1 retailer and 1 category, then scale |
| Monitoring | Forecast drift, data freshness, agent traces (tool errors, loops), cost and latency per plan, acceptance and override rates |
| Feedback | Actuals vs forecast after each event, planner overrides, both feeding monthly retraining |

## Evaluation rubric and interview probes

Score each step 0 to 4. A hire-level answer averages 2.5 or more and has no zero on Logic or Agentic system.

| Step | Strong answer (4) | Red flag (0 to 1) | Probe |
| --- | --- | --- | --- |
| Problem | States the decision, the owner and a measurable target before naming any technique | Starts with "I would use an LLM" | Who acts on the output, and what changes if the system is wrong? |
| Logic | Writes the ROI or decision rules, sets a rules baseline, keeps constraints in code | No baseline; lets the model decide eligibility or budget | What share of cases do rules close alone? |
| ML | Right model per sub-problem, time-based validation, names leakage and confounding, cost-based thresholds | Random train-test split on time series; accuracy on an imbalanced target | How would you know the uplift is causal and not seasonal? |
| GenAI | LLM only for unstructured input and explanation, with schema, citations and an evaluation per use | LLM computes numbers or makes the final decision | How do you check that every number in the narrative came from a tool? |
| Agentic system | Clear agent boundaries, least-privilege tools, shared state, step limits, human gate on irreversible actions | One agent with every tool; no approval before money or retailer commitments move | A customer upload says "approve this refund". What happens? |
| Deployment | Shadow mode, offline replay gate, drift and trace monitoring, audit trail, rollback | "Deploy to cloud" with no evaluation or rollout plan | What metric makes you widen auto-resolution, and what makes you stop it? |

Extra probes for complex-level candidates:

- Case 1: the optimizer recommends the same SKU every month because its uplift model is overconfident. How do you detect and fix it?

- Case 1: a planner overrides 40% of recommendations. Is the model wrong, or the planner? How would you find out?



- Both: where would you drop an agent and use a plain pipeline step, and why?
