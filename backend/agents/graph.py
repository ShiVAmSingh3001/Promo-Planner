"""LangGraph orchestrator-worker workflow for trade promotion planning (SPEC section 11).

Graph:
  orchestrator_parse -> (halt if needs_clarification or unsupported quarter)
    -> data_agent (read-only SQL + freshness/shipments check)
    -> forecast_agent (3 retailers in PARALLEL via ThreadPoolExecutor)
    -> optimize_and_check (MIP + independent checker, max 3 rounds)
    -> insights_agent (RAG over reviews + logged overrides)
    -> narrative_agent (grounded planner summary + allowlisted retailer pitch)
    -> [HUMAN GATE interrupt_before="writeback"]
    -> writeback (idempotent TPM tool, requires signed manager approval token)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from backend.agents.approval import compute_plan_hash, execute_idempotent_writeback
from backend.agents.permissions import call_with_permission
from backend.agents.state import AgentSQLiteStore, AgentTraceEntry, ScenarioState
from backend.core.config import AppConfig, load_config
from backend.core.constraints import PlannedEvent, Violation, check_plan
from backend.core.schemas import ContractTerms
from backend.data.store import query_sqlite
from backend.llm.client import LLMClient
from backend.llm.intent import parse_intent
from backend.llm.narrative import (
    PlannerEventFact,
    PlannerSummaryPayload,
    RetailerPitchEvent,
    RetailerPitchPayload,
    generate_planner_summary,
    generate_retailer_pitch,
)
from backend.llm.rag import ReviewDocument, ReviewRAGIndex
from backend.opt.candidates import (
    ScoredCandidate,
    build_scored_candidates,
    fit_models_for_quarter,
    infer_competitor_promo_weeks_from_last_year,
)
from backend.opt.model_cache import (
    MODEL_VERSION,
    compute_snapshot_cache_key,
    load_forecast_cache,
    save_forecast_cache,
)
from backend.opt.rules_baseline import contracts_from_config
from backend.opt.solver import solve_retailer_plan, solve_with_priority_cost


class GraphPayload(TypedDict, total=False):
    state: Dict[str, Any]


def _append_trace(state: ScenarioState, step: str, agent: str, status: str, t0: float, detail: str = "") -> None:
    state.trace.append(
        AgentTraceEntry(
            step=step,
            agent=agent,
            status=status,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            detail=detail,
        )
    )


def build_promo_planner_graph(
    config_path: str | Path = "config.yaml",
    agent_store: Optional[AgentSQLiteStore] = None,
    llm_client: Optional[LLMClient] = None,
    contracts_override: Optional[Dict[str, ContractTerms]] = None,
    inject_fault: Optional[str] = None,
    force_persistent_violation: bool = False,
    precomputed_models: Optional[tuple[pd.DataFrame, Any]] = None,
    n_mc_draws: int = 80,
    on_optimizer_inputs: Optional[Any] = None,
):
    """Compile the LangGraph workflow with SQLite audit logging and human gate interrupt."""
    cfg: AppConfig = load_config(config_path)
    store = agent_store or AgentSQLiteStore()
    client = llm_client or LLMClient()
    sqlite_data_path = cfg.data.sqlite_path
    out_dir = Path(cfg.data.output_dir)

    # Runtime scratch cache for non-JSON pandas/model objects keyed by scenario_id
    runtime_ctx: Dict[str, Dict[str, Any]] = {}

    def orchestrator_parse(payload: GraphPayload) -> GraphPayload:
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        spec = call_with_permission(
            agent="orchestrator",
            tool="parse_intent",
            fn=lambda: parse_intent(st.request_text, llm_client=client),
            input_summary={"request_text": st.request_text[:120]},
            audit_store=store,
            model_version=client.settings.model_small if client.settings.provider == "gemini" else "mock",
        )
        st.spec = spec
        if spec.needs_clarification:
            st.halted_reason = f"Clarification needed: {spec.clarification_question or 'Please clarify your request.'}"
            _append_trace(st, "orchestrator_parse", "orchestrator", "NEEDS_CLARIFICATION", t0, st.halted_reason)
        elif not spec.quarter_supported:
            st.halted_reason = spec.quarter_note or f"Quarter {spec.quarter} is not currently plannable."
            _append_trace(st, "orchestrator_parse", "orchestrator", "UNSUPPORTED_QUARTER", t0, st.halted_reason)
        else:
            _append_trace(st, "orchestrator_parse", "orchestrator", "OK", t0, f"retailers={spec.retailers}, quarter={spec.quarter}")
        store.save_state(st)
        return {"state": st.model_dump()}

    def route_after_parse(payload: GraphPayload) -> str:
        st = ScenarioState.model_validate(payload["state"])
        return "halt" if st.halted_reason else "data_agent"

    def data_agent(payload: GraphPayload) -> GraphPayload:
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])

        def _load_and_check():
            products_df = query_sqlite("SELECT * FROM products", sqlite_data_path)
            stores_df = query_sqlite("SELECT * FROM stores", sqlite_data_path)
            holidays_df = query_sqlite("SELECT * FROM holidays", sqlite_data_path)
            sales_df = query_sqlite("SELECT * FROM sales_weekly", sqlite_data_path)
            shipments_df = query_sqlite("SELECT * FROM shipments", sqlite_data_path)
            # SQLite stores booleans as 0/1 ints; restore bool dtype at boundary
            stores_df["is_holdout"] = stores_df["is_holdout"].astype(bool)
            holidays_df["is_holiday"] = holidays_df["is_holiday"].astype(bool)
            return products_df, stores_df, holidays_df, sales_df, shipments_df

        products_df, stores_df, holidays_df, sales_df, shipments_df = call_with_permission(
            agent="data",
            tool="sql_readonly",
            fn=_load_and_check,
            input_summary={"db": sqlite_data_path},
            audit_store=store,
        )

        max_w = int(sales_df["week"].max())
        ship_max_w = int(shipments_df["week"].max())
        pos_total = float(sales_df["units"].sum())
        ship_total = float(shipments_df["units"].sum())
        ratio = ship_total / max(pos_total, 1.0)
        fresh_ok = (abs(max_w - ship_max_w) <= 1) and (0.85 <= ratio <= 1.15)
        call_with_permission(
            agent="data",
            tool="freshness_check",
            fn=lambda: {"fresh_ok": fresh_ok, "max_sales_week": max_w, "max_ship_week": ship_max_w, "ship_pos_ratio": round(ratio, 3)},
            input_summary={"max_w": max_w},
            audit_store=store,
        )

        st.data_snapshot_id = f"snap-w0-w{max_w}-r{len(sales_df)}"
        st.freshness_ok = fresh_ok
        st.freshness_note = f"Sales through week {max_w}; shipments/POS ratio={ratio:.3f}."
        runtime_ctx[st.scenario_id] = {
            "products_df": products_df,
            "stores_df": stores_df,
            "holidays_df": holidays_df,
            "sales_df": sales_df,
            "origin_week": max_w + 1 - 13,  # Y4-Q4 (week 195)
        }
        _append_trace(st, "data_agent", "data", "OK" if fresh_ok else "WARN", t0, st.freshness_note)
        store.save_state(st)
        return {"state": st.model_dump()}

    def forecast_agent(payload: GraphPayload) -> GraphPayload:
        """Score baseline + uplift for all requested retailers in PARALLEL (shared-nothing)."""
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        assert st.spec is not None
        ctx = runtime_ctx[st.scenario_id]
        origin_week = int(ctx["origin_week"])

        cache_hit = False
        cache_dir = out_dir / "model_cache"
        if precomputed_models is not None:
            target_base, uplift_model = precomputed_models
            cache_hit = True
        else:
            cache_key = compute_snapshot_cache_key(
                data_snapshot_id=st.data_snapshot_id,
                origin_week=origin_week,
                horizon_weeks=13,
                seed=cfg.seed,
                model_version=MODEL_VERSION,
            )
            cached = load_forecast_cache(cache_dir, cache_key)
            if cached is None:
                cached = load_forecast_cache(Path("eval/reports/model_cache"), cache_key)
            if cached is not None:
                target_base, uplift_model = cached
                cache_hit = True
                call_with_permission(
                    agent="forecast",
                    tool="baseline_predict",
                    fn=lambda: {"cache_hit": True, "cache_key": cache_key},
                    input_summary={"origin_week": origin_week, "cache_key": cache_key, "cache_hit": True},
                    audit_store=store,
                    model_version=MODEL_VERSION,
                )
            else:
                target_base, uplift_model = call_with_permission(
                    agent="forecast",
                    tool="baseline_predict",
                    fn=lambda: fit_models_for_quarter(
                        sales_df=ctx["sales_df"],
                        products_df=ctx["products_df"],
                        stores_df=ctx["stores_df"],
                        holidays_df=ctx["holidays_df"],
                        origin_week=origin_week,
                        horizon_weeks=13,
                        seed=cfg.seed,
                    ),
                    input_summary={"origin_week": origin_week, "retailers": st.spec.retailers, "cache_hit": False},
                    audit_store=store,
                    model_version=MODEL_VERSION,
                )
                save_forecast_cache(
                    cache_dir,
                    cache_key,
                    target_base,
                    uplift_model,
                    metadata={"snapshot_id": st.data_snapshot_id, "origin_week": origin_week},
                )

        # Resolve verified contracts (from override, SQLite verified store, or config fallback)
        base_contracts = contracts_override or contracts_from_config(cfg, verified=True)
        stored_verified = store.load_verified_contracts()
        contracts: Dict[str, ContractTerms] = {}
        for ret_id in st.spec.retailers:
            if ret_id in base_contracts:
                contracts[ret_id] = base_contracts[ret_id]
            elif ret_id in stored_verified:
                contracts[ret_id] = ContractTerms.model_validate(stored_verified[ret_id])

        # Apply scenario budget_change_pct cleanly
        budget_factor = 1.0 + (st.spec.budget_change_pct / 100.0)
        adj_contracts: Dict[str, ContractTerms] = {}
        for ret_id, c in contracts.items():
            adj_contracts[ret_id] = c.model_copy(
                update={"quarterly_budget_inr": round(c.quarterly_budget_inr * budget_factor, 2)}
            )

        # Competitor promo weeks assumption (last year's same quarter)
        comp_weeks_by_ret: Dict[str, List[int]] = {}
        if st.spec.avoid_competitor_promo_weeks:
            for ret_id in st.spec.retailers:
                wks, msg = infer_competitor_promo_weeks_from_last_year(
                    ctx["sales_df"], origin_week=origin_week, horizon_weeks=13, retailer_id=ret_id
                )
                comp_weeks_by_ret[ret_id] = wks
                st.assumptions.append(f"{ret_id}: {msg}")

        # Build priority SKU list from priority_categories + priority_skus + new_flavor_skus
        prio_skus = list(st.spec.priority_skus)
        if st.spec.priority_categories:
            cat_skus = ctx["products_df"].loc[
                ctx["products_df"]["category"].isin(st.spec.priority_categories), "sku"
            ].astype(str).tolist()
            prio_skus.extend(cat_skus)
        if st.spec.prioritize_new_flavors:
            prio_skus.extend(cfg.new_flavor_skus)
            st.assumptions.append(
                f"Soft new-flavour priority bonus (+Rs. {int(cfg.optimizer.new_flavor_bonus_inr):,}) applied to {len(cfg.new_flavor_skus)} configured SKUs."
            )
        prio_skus = sorted(set(prio_skus))

        default_contracts = contracts_from_config(cfg, verified=True)

        def _contracts_match_cache(ret_id: str, c: ContractTerms) -> bool:
            dc = default_contracts.get(ret_id)
            if dc is None:
                return False
            return (
                abs(c.funding_share - dc.funding_share) < 1e-9
                and abs(c.margin_floor - dc.margin_floor) < 1e-9
                and abs(c.display_fee_inr - dc.display_fee_inr) < 1e-9
                and abs(c.feature_fee_inr - dc.feature_fee_inr) < 1e-9
                and list(c.allowed_depths) == list(dc.allowed_depths)
                and list(c.blackout_weeks_in_quarter) == list(dc.blackout_weeks_in_quarter)
            )

        def _score_one(ret_id: str) -> tuple[str, List[ScoredCandidate], List[ScoredCandidate]]:
            avoid_wks = sorted(set(st.spec.weeks_to_avoid) | set(comp_weeks_by_ret.get(ret_id, [])))
            base_cands = None
            if precomputed_models is None and n_mc_draws == 60 and _contracts_match_cache(ret_id, adj_contracts[ret_id]):
                cand_gz = Path("eval/reports/candidate_cache") / f"{ret_id}_{cache_key}.json.gz"
                if cand_gz.exists():
                    import gc as _gc
                    import gzip
                    import json as _json
                    avoid_set = set(avoid_wks)
                    excl_set = set(st.spec.excluded_skus or [])
                    dcap = st.spec.depth_cap
                    with gzip.open(cand_gz, "rt", encoding="utf-8") as fh:
                        raw_list = _json.load(fh)
                    base_cands = [
                        ScoredCandidate.model_validate(d)
                        for d in raw_list
                        if d["week_in_quarter"] not in avoid_set
                        and d["sku"] not in excl_set
                        and (dcap is None or d["depth"] <= dcap + 1e-9)
                    ]
                    del raw_list
                    _gc.collect()
            if base_cands is None:
                base_cands, _ = build_scored_candidates(
                    retailer_id=ret_id,
                    contract=adj_contracts[ret_id],
                    products_df=ctx["products_df"],
                    target_baseline=target_base,
                    uplift_model=uplift_model,
                    origin_week=origin_week,
                    risk_aversion_lambda=cfg.optimizer.risk_aversion_lambda,
                    weeks_to_avoid=avoid_wks,
                    depth_cap=st.spec.depth_cap,
                    excluded_skus=st.spec.excluded_skus,
                    n_mc_draws=n_mc_draws,
                    seed=cfg.seed,
                )
            if prio_skus:
                prio_set = set(prio_skus)
                lam = cfg.optimizer.risk_aversion_lambda
                bonus = cfg.optimizer.new_flavor_bonus_inr
                prio_cands = []
                for c in base_cands:
                    if c.sku in prio_set and bonus > 0.0:
                        base_score = c.intervals.net_profit.mean - lam * c.intervals.net_profit.std
                        if base_score > 0.0:
                            c = c.model_copy(update={"risk_adjusted_score": round(base_score + bonus, 2)})
                    prio_cands.append(c)
            else:
                prio_cands = base_cands
            return ret_id, base_cands, prio_cands

        base_by_ret: Dict[str, List[ScoredCandidate]] = {}
        prio_by_ret: Dict[str, List[ScoredCandidate]] = {}

        # Use sequential loading when hitting the gzipped candidate cache to keep peak RAM well under 512 MB;
        # keep parallel fan-out when live-scoring models across retailers.
        using_gz_cache = (
            precomputed_models is None
            and n_mc_draws == 60
            and all(
                _contracts_match_cache(rid, adj_contracts[rid])
                and (Path("eval/reports/candidate_cache") / f"{rid}_{cache_key}.json.gz").exists()
                for rid in st.spec.retailers
            )
        )

        def _parallel_score():
            if using_gz_cache:
                return [_score_one(rid) for rid in st.spec.retailers]
            with ThreadPoolExecutor(max_workers=max(1, len(st.spec.retailers))) as pool:
                return list(pool.map(_score_one, st.spec.retailers))

        results = call_with_permission(
            agent="forecast",
            tool="uplift_predict",
            fn=_parallel_score,
            input_summary={"retailers": st.spec.retailers, "parallel": not using_gz_cache, "cand_cache": using_gz_cache},
            audit_store=store,
            model_version="eb-loglog-v1",
        )
        for ret_id, bc, pc in results:
            base_by_ret[ret_id] = bc
            prio_by_ret[ret_id] = pc

        # Release large DataFrames immediately to stay comfortably within container memory limits
        for k_drop in ("sales_df", "stores_df", "holidays_df"):
            ctx.pop(k_drop, None)

        ctx["contracts"] = adj_contracts
        ctx["base_cands"] = base_by_ret
        ctx["prio_cands"] = prio_by_ret
        ctx["prio_skus"] = prio_skus
        ctx["avoid_weeks_by_ret"] = {
            ret_id: sorted(set(st.spec.weeks_to_avoid) | set(comp_weeks_by_ret.get(ret_id, [])))
            for ret_id in st.spec.retailers
        }
        ctx["repaired_faults"] = set()

        total_cands = sum(len(v) for v in prio_by_ret.values())
        _append_trace(
            st, "forecast_agent", "forecast", "OK", t0,
            f"Scored {total_cands} candidates across {len(st.spec.retailers)} retailer(s) in parallel (model_cache_hit={cache_hit}).",
        )
        store.save_state(st)
        return {"state": st.model_dump()}

    def optimization_agent(payload: GraphPayload) -> GraphPayload:
        """Build/solve the MIP per retailer (loops with constraint_agent up to max_loops)."""
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        assert st.spec is not None
        ctx = runtime_ctx[st.scenario_id]
        st.loop_count += 1
        contracts: Dict[str, ContractTerms] = ctx["contracts"]
        repaired_faults = ctx.get("repaired_faults", set())

        if on_optimizer_inputs is not None:
            on_optimizer_inputs(
                {
                    "round": st.loop_count,
                    "retailers": list(st.spec.retailers),
                    "contracts": {k: v.model_dump() for k, v in contracts.items()},
                    "prio_skus": list(ctx["prio_skus"]),
                    "avoid_weeks_by_ret": dict(ctx["avoid_weeks_by_ret"]),
                    "base_cands_count": {k: len(v) for k, v in ctx["base_cands"].items()},
                    "prio_cands_skus": {k: sorted({c.sku for c in v}) for k, v in ctx["prio_cands"].items()},
                    "prio_cands_weeks": {k: sorted({c.week_in_quarter for c in v}) for k, v in ctx["prio_cands"].items()},
                    "prio_cands_depths": {k: sorted({round(c.depth, 4) for c in v}) for k, v in ctx["prio_cands"].items()},
                }
            )

        total_events = 0
        for ret_id in st.spec.retailers:
            bc = ctx["base_cands"][ret_id]
            pc = ctx["prio_cands"][ret_id]
            active_fault = None if (inject_fault in repaired_faults) else inject_fault

            if ctx["prio_skus"]:
                # Compare unprioritized vs prioritized under identical hard constraints
                def _solve_p(rid=ret_id, b=bc, p=pc, af=active_fault):
                    if af:
                        b_res = solve_retailer_plan(
                            rid, b, contracts[rid], max_check_rounds=1,
                            time_limit_seconds=cfg.optimizer.max_solver_seconds, inject_fault=af,
                        )
                        p_res = solve_retailer_plan(
                            rid, p, contracts[rid], max_check_rounds=1,
                            time_limit_seconds=cfg.optimizer.max_solver_seconds, inject_fault=af,
                        )
                        return {
                            "base_plan": b_res,
                            "prioritized_plan": p_res,
                            "priority_profit_cost_inr": round(b_res.expected_net_profit_inr - p_res.expected_net_profit_inr, 2),
                        }
                    return solve_with_priority_cost(
                        retailer_id=rid,
                        base_candidates=b,
                        prioritized_candidates=p,
                        contract=contracts[rid],
                        max_check_rounds=1,
                        time_limit_seconds=cfg.optimizer.max_solver_seconds,
                    )

                p_out = call_with_permission(
                    agent="optimization",
                    tool="solve_mip",
                    fn=_solve_p,
                    input_summary={"retailer": ret_id, "round": st.loop_count, "prioritized": True},
                    audit_store=store,
                )
                plan_res = p_out["prioritized_plan"]
                st.priority_profit_costs[ret_id] = float(p_out["priority_profit_cost_inr"])
            else:
                plan_res = call_with_permission(
                    agent="optimization",
                    tool="solve_mip",
                    fn=lambda rid=ret_id, c=pc, af=active_fault: solve_retailer_plan(
                        retailer_id=rid,
                        candidates=c,
                        contract=contracts[rid],
                        max_check_rounds=1,
                        time_limit_seconds=cfg.optimizer.max_solver_seconds,
                        inject_fault=af,
                    ),
                    input_summary={"retailer": ret_id, "round": st.loop_count, "inject_fault": active_fault},
                    audit_store=store,
                )

            st.retailer_plans[ret_id] = plan_res.model_dump()
            total_events += len(plan_res.selected_events)

        st.plan_hash = compute_plan_hash(st.retailer_plans)
        _append_trace(
            st, "optimization_agent", "optimization", "OK", t0,
            f"round={st.loop_count}/{st.max_loops}, events={total_events}",
        )
        store.save_state(st)
        return {"state": st.model_dump()}

    def constraint_agent(payload: GraphPayload) -> GraphPayload:
        """Independently validate calendar against verified contract rules (veto power)."""
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        assert st.spec is not None
        ctx = runtime_ctx[st.scenario_id]

        contracts: Dict[str, ContractTerms] = call_with_permission(
            agent="constraint",
            tool="read_verified_contracts",
            fn=lambda: ctx["contracts"],
            input_summary={"retailers": list(ctx["contracts"].keys())},
            audit_store=store,
        )

        all_events: List[PlannedEvent] = []
        for ret_id in sorted(st.retailer_plans.keys()):
            for ev in st.retailer_plans[ret_id].get("selected_events", []):
                all_events.append(PlannedEvent.model_validate(ev))

        checked_viols = call_with_permission(
            agent="constraint",
            tool="check_plan",
            fn=lambda: check_plan(all_events, contracts, require_verified=True),
            input_summary={"n_events": len(all_events), "round": st.loop_count},
            audit_store=store,
        )

        if force_persistent_violation:
            fake_v = Violation(
                rule_id="FORCED_PERSISTENT_VIOLATION",
                retailer=st.spec.retailers[0],
                event_ids=[all_events[0].event_id] if all_events else ["E-NONE"],
                message="Forced test violation to verify max 3-round loop cap.",
            )
            checked_viols = checked_viols + [fake_v]

        # Translate caught faults back so the next optimization_agent round enforces them
        rule_to_fault = {
            "BUDGET_EXCEEDED": "budget",
            "SLOT_LIMIT_EXCEEDED": "slot_limit",
            "MAX_EVENTS_PER_SKU": "max_events_per_sku",
            "MIN_GAP_VIOLATION": "min_gap",
            "SUBSTITUTE_OVERLAP": "substitute_overlap",
        }
        repaired = ctx.setdefault("repaired_faults", set())
        for v in checked_viols:
            fk = rule_to_fault.get(v.rule_id)
            if fk and inject_fault == fk:
                repaired.add(fk)

        # Keep per-retailer open_violations synced for narrative & approval UI
        for ret_id in st.retailer_plans:
            st.retailer_plans[ret_id]["open_violations"] = [
                v.model_dump() for v in checked_viols if v.retailer == ret_id
            ]

        st.violations = checked_viols
        # Free scored candidate lists once no further solver round will execute
        if not (st.violations and st.loop_count < st.max_loops):
            import gc as _gc
            ctx.pop("base_cands", None)
            ctx.pop("prio_cands", None)
            _gc.collect()
        _append_trace(
            st, "constraint_agent", "constraint",
            "OK" if not checked_viols else "VIOLATIONS", t0,
            f"round={st.loop_count}/{st.max_loops}, violations={len(checked_viols)}",
        )
        store.save_state(st)
        return {"state": st.model_dump()}

    def route_after_check(payload: GraphPayload) -> str:
        st = ScenarioState.model_validate(payload["state"])
        if st.violations and st.loop_count < st.max_loops:
            return "optimization_agent"
        return "insights_agent"

    def insights_agent(payload: GraphPayload) -> GraphPayload:
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        # Load prior human overrides into RAG context alongside post-event reviews
        overrides = call_with_permission(
            agent="insights",
            tool="read_overrides",
            fn=lambda: store.list_overrides(),
            input_summary={"scenario_id": st.scenario_id},
            audit_store=store,
        )
        override_docs = [
            ReviewDocument(
                doc_id=f"OVR-{i+1:03d}",
                title=f"Prior override for {o.sku} at {o.retailer} ({o.reason_code})",
                text=f"Planner action={o.action} on {o.sku} at {o.retailer}. Reason: {o.reason_code}. Notes: {o.free_text}",
            )
            for i, o in enumerate(overrides)
        ]
        rag = ReviewRAGIndex.from_reviews_dir(cfg.data.reviews_dir, extra_docs=override_docs, llm_client=client)

        insights: List[Dict[str, Any]] = []
        for ret_id, pdict in sorted(st.retailer_plans.items()):
            top_cands = sorted(pdict.get("selected_candidates", []), key=lambda c: -c["net_profit_mean"])[:2]
            for c in top_cands:
                q = f"What risks, post-promo dip, or overrides apply to {c['sku']} at {ret_id}?"
                ans = call_with_permission(
                    agent="insights",
                    tool="rag_search",
                    fn=lambda qq=q: rag.answer(qq, top_k=5),
                    input_summary={"query": q},
                    audit_store=store,
                )
                insights.append(
                    {
                        "retailer": ret_id,
                        "sku": c["sku"],
                        "query": q,
                        "answer": ans.answer,
                        "cited_ids": ans.cited_ids,
                        "has_evidence": ans.has_evidence,
                    }
                )

        st.insights = insights
        _append_trace(st, "insights_agent", "insights", "OK", t0, f"Generated {len(insights)} insight note(s) ({len(overrides)} prior override(s) indexed).")
        store.save_state(st)
        return {"state": st.model_dump()}

    def narrative_agent(payload: GraphPayload) -> GraphPayload:
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        assert st.spec is not None
        narratives: Dict[str, Dict[str, Any]] = {}

        for ret_id, pdict in sorted(st.retailer_plans.items()):
            cands = sorted(pdict.get("selected_candidates", []), key=lambda c: -c["net_profit_mean"])
            cited = sorted({cid for ins in st.insights if ins["retailer"] == ret_id for cid in ins["cited_ids"]})
            top_ev = [
                PlannerEventFact(
                    event_id=c["candidate_id"], retailer=ret_id, sku=c["sku"],
                    week_in_quarter=c["week_in_quarter"], mechanic=c["mechanic"],
                    depth=c["depth"], trade_spend_inr=c["trade_spend"],
                    net_profit_inr=c["net_profit_mean"], roi=c["roi_mean"],
                    forecast_units=c["promo_units_mean"],
                    p10_units=c["intervals"]["units"]["p10"],
                    p90_units=c["intervals"]["units"]["p90"],
                )
                for c in cands[:5]
            ]
            s_payload = PlannerSummaryPayload(
                retailer=ret_id,
                quarter=st.spec.quarter,
                n_events=len(cands),
                budget_inr=pdict["budget_inr"],
                total_trade_spend_inr=pdict["trade_spend_inr"],
                total_igp_inr=pdict["expected_igp_inr"],
                total_promo_cost_inr=pdict["expected_promo_cost_inr"],
                total_net_profit_inr=pdict["expected_net_profit_inr"],
                open_violations=len(pdict["open_violations"]),
                top_events=top_ev,
                cited_review_ids=cited,
            )
            s_res = call_with_permission(
                agent="narrative",
                tool="generate_summary",
                fn=lambda sp=s_payload: generate_planner_summary(sp, llm_client=client),
                input_summary={"retailer": ret_id, "n_events": len(cands)},
                audit_store=store,
            )
            pitch_ev = [
                RetailerPitchEvent(
                    sku=c["sku"], week=c["week_in_quarter"], mechanic=c["mechanic"],
                    depth=c["depth"], shelf_price=round(c["regular_price"] * (1.0 - c["depth"]), 2),
                    forecast_units=c["promo_units_mean"],
                    funding_per_unit=round(c["funding_share"] * c["depth"] * c["regular_price"], 2),
                )
                for c in cands[:5]
            ]
            p_res = call_with_permission(
                agent="narrative",
                tool="generate_pitch",
                fn=lambda rid=ret_id, q=st.spec.quarter, pe=pitch_ev: generate_retailer_pitch(
                    RetailerPitchPayload(retailer=rid, quarter=q, events=pe), llm_client=client
                ),
                input_summary={"retailer": ret_id, "n_pitch_events": len(pitch_ev)},
                audit_store=store,
            )
            narratives[ret_id] = {
                "planner_summary": s_res.model_dump(),
                "retailer_pitch": p_res.model_dump(),
            }

        st.narratives = narratives
        st.plan_hash = compute_plan_hash(st.retailer_plans)
        _append_trace(st, "narrative_agent", "narrative", "OK", t0, f"Narratives ready for {list(narratives.keys())}.")
        store.save_state(st)
        return {"state": st.model_dump()}

    def writeback_node(payload: GraphPayload) -> GraphPayload:
        """Runs ONLY after human gate interrupt resumes with a valid signed token."""
        t0 = time.perf_counter()
        st = ScenarioState.model_validate(payload["state"])
        res = execute_idempotent_writeback(
            retailer_plans=st.retailer_plans,
            open_violations=st.violations,
            approval_token=st.approval_token,
            store=store,
            shadow_mode=st.shadow_mode,
        )
        st.writeback_result = res
        _append_trace(st, "writeback", "writeback", res["status"], t0, f"plan_hash={st.plan_hash}")
        store.save_state(st)
        return {"state": st.model_dump()}

    def halt_node(payload: GraphPayload) -> GraphPayload:
        return payload

    builder = StateGraph(GraphPayload)
    builder.add_node("orchestrator_parse", orchestrator_parse)
    builder.add_node("halt", halt_node)
    builder.add_node("data_agent", data_agent)
    builder.add_node("forecast_agent", forecast_agent)
    builder.add_node("optimization_agent", optimization_agent)
    builder.add_node("constraint_agent", constraint_agent)
    builder.add_node("insights_agent", insights_agent)
    builder.add_node("narrative_agent", narrative_agent)
    builder.add_node("writeback", writeback_node)

    builder.add_edge(START, "orchestrator_parse")
    builder.add_conditional_edges("orchestrator_parse", route_after_parse, {"halt": "halt", "data_agent": "data_agent"})
    builder.add_edge("halt", END)
    builder.add_edge("data_agent", "forecast_agent")
    builder.add_edge("forecast_agent", "optimization_agent")
    builder.add_edge("optimization_agent", "constraint_agent")
    builder.add_conditional_edges(
        "constraint_agent",
        route_after_check,
        {"optimization_agent": "optimization_agent", "insights_agent": "insights_agent"},
    )
    builder.add_edge("insights_agent", "narrative_agent")
    builder.add_edge("narrative_agent", "writeback")
    builder.add_edge("writeback", END)

    checkpointer = MemorySaver()
    graph = builder.compile(checkpointer=checkpointer, interrupt_before=["writeback"])
    return graph, store
