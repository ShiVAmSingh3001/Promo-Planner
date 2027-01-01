"""FastAPI backend for Promo Planner (SPEC section 12).

Enforces server-side role checks (X-User-Role: planner | manager), persists
state/audit/overrides/verified contracts/write-backs in SQLite, computes
pure-Python rationales and all 8 per-event rule checks, and serves honest
quality/monitoring metrics.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.agents.approval import (
    compute_plan_hash,
    execute_idempotent_writeback,
    issue_approval_token,
)
from backend.agents.graph import build_promo_planner_graph
from backend.agents.state import AgentSQLiteStore, OverrideRecord, ScenarioState
from backend.core.config import load_config
from backend.core.constraints import PlannedEvent, Violation, check_plan
from backend.core.money import compute_event_economics_from_prices, retailer_promo_margin
from backend.core.schemas import ContractTerms
from backend.data.store import load_table
from backend.llm.client import LLMClient, get_llm_settings
from backend.llm.contracts import extract_contract_from_pdf
from backend.llm.intent import ScenarioSpec, parse_intent
from backend.opt.candidates import infer_competitor_promo_weeks_from_last_year
from backend.opt.rules_baseline import contracts_from_config


ACTIVE_SCENARIO_KEY = "ACTIVE-SCENARIO"
_RUNTIME_LLM_PROVIDER: Optional[str] = None
app = FastAPI(title="Promo Planner API", version="0.1.0")

import os

_cors_raw = os.environ.get("CORS_ORIGINS", "*").strip()
_cors_origins = ["*"] if _cors_raw == "*" else [o.strip().rstrip("/") for o in _cors_raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _cfg():
    return load_config("config.yaml")


def _store() -> AgentSQLiteStore:
    return AgentSQLiteStore("data/generated/agent_state.db")


def _active_llm_settings():
    return get_llm_settings(provider_override=_RUNTIME_LLM_PROVIDER)


def _client() -> LLMClient:
    return LLMClient(_active_llm_settings())


def _is_shadow_mode() -> bool:
    import os
    return os.environ.get("SHADOW_MODE", "false").strip().lower() in ("1", "true", "yes")


def _effective_contracts(store: AgentSQLiteStore) -> Dict[str, ContractTerms]:
    cfg = _cfg()
    base = contracts_from_config(cfg, verified=True)
    stored = store.load_verified_contracts()
    for ret_id, cdict in stored.items():
        base[ret_id] = ContractTerms.model_validate(cdict)
    return base


def _build_event_rationale(cand: Dict[str, Any], is_new_flavor: bool) -> str:
    """Build concise rationale purely in Python from deterministic tool outputs (no LLM call)."""
    b = float(cand["baseline_units"])
    u = float(cand["promo_units_mean"])
    lift_pct = (u - b) / max(b, 1.0) * 100.0
    m = float(cand["wholesale_price"]) - float(cand["unit_cost"])
    dip_cost = float(cand.get("dip_units", 0.0)) * m
    cannib_cost = float(cand.get("cannibalization_margin_lost", 0.0))
    depth_pct = int(round(float(cand["depth"]) * 100))
    roi_val = cand.get("roi_mean")
    roi_txt = f"{roi_val * 100:+.1f}%" if roi_val is not None else "N/A"
    nf_note = " Flagged as new-flavour priority SKU (soft bonus applied only in solver objective)." if is_new_flavor else ""
    return (
        f"{depth_pct}% {cand.get('mechanic', 'price_off')} in W{cand['week_in_quarter']}: "
        f"model uplift {lift_pct:+.1f}% ({int(round(u)):,} vs {int(round(b)):,} base units), "
        f"ROI {roi_txt}, model net profit ₹{cand['net_profit_mean']:,.0f} "
        f"after dip cost ₹{dip_cost:,.0f} and sister-SKU cannibalization ₹{cannib_cost:,.0f}; "
        f"trade spend ₹{cand['trade_spend']:,.0f}.{nf_note}"
    )


def _evaluate_all_8_rules(
    ev: Dict[str, Any],
    retailer_events: List[PlannedEvent],
    contract: ContractTerms,
) -> List[Dict[str, Any]]:
    """Return explicit PASS/FAIL status for ALL 8 contract rules on one event."""
    pe = PlannedEvent.model_validate(ev)
    ret_spend = sum(e.trade_spend() for e in retailer_events)
    wk_events = [e for e in retailer_events if e.week_in_quarter == pe.week_in_quarter]
    sku_events = sorted(
        [e for e in retailer_events if e.sku == pe.sku],
        key=lambda e: (e.week_in_quarter, e.event_id),
    )
    min_gap_seen: Optional[int] = None
    for a, b in zip(sku_events, sku_events[1:]):
        g = b.week_in_quarter - a.week_in_quarter
        if min_gap_seen is None or g < min_gap_seen:
            min_gap_seen = g

    sub_overlap = [
        e.sku for e in wk_events if e.substitute_group == pe.substitute_group and e.sku != pe.sku
    ]
    ret_margin = retailer_promo_margin(pe.regular_price, pe.wholesale_price, pe.depth, pe.funding_share)
    depth_ok = any(abs(pe.depth - d) <= 1e-6 for d in contract.allowed_depths)
    blackout_ok = pe.week_in_quarter not in contract.blackout_weeks_in_quarter

    return [
        {
            "rule_id": "BUDGET",
            "label": "Budget",
            "passed": ret_spend <= contract.quarterly_budget_inr + 1e-6,
            "detail": f"₹{ret_spend:,.0f} / ₹{contract.quarterly_budget_inr:,.0f}",
        },
        {
            "rule_id": "SLOT_LIMIT",
            "label": "Slot limit",
            "passed": len(wk_events) <= contract.slot_limit_per_week,
            "detail": f"{len(wk_events)} / {contract.slot_limit_per_week} in W{pe.week_in_quarter}",
        },
        {
            "rule_id": "MAX_EVENTS_PER_SKU",
            "label": "Max events / SKU",
            "passed": len(sku_events) <= contract.max_events_per_sku_quarter,
            "detail": f"{len(sku_events)} / {contract.max_events_per_sku_quarter} for {pe.sku}",
        },
        {
            "rule_id": "MIN_GAP",
            "label": "Min gap (weeks)",
            "passed": True if min_gap_seen is None else (min_gap_seen >= contract.min_gap_weeks),
            "detail": f"{min_gap_seen}w gap (min {contract.min_gap_weeks}w)" if min_gap_seen is not None else f"Single event (min {contract.min_gap_weeks}w)",
        },
        {
            "rule_id": "DEPTH_BAND",
            "label": "Depth band",
            "passed": depth_ok,
            "detail": f"{int(round(pe.depth * 100))}% in {[int(round(d * 100)) for d in contract.allowed_depths]}%",
        },
        {
            "rule_id": "MARGIN_FLOOR",
            "label": "Margin floor",
            "passed": ret_margin >= contract.margin_floor - 1e-9,
            "detail": f"{ret_margin * 100:.1f}% >= {contract.margin_floor * 100:.1f}%",
        },
        {
            "rule_id": "SUBSTITUTE_OVERLAP",
            "label": "Substitute overlap",
            "passed": len(sub_overlap) == 0,
            "detail": f"Conflicts with {sorted(set(sub_overlap))}" if sub_overlap else f"No overlap in {pe.substitute_group}",
        },
        {
            "rule_id": "BLACKOUT_WEEKS",
            "label": "Blackout weeks",
            "passed": blackout_ok,
            "detail": f"W{pe.week_in_quarter} blocked ({contract.blackout_weeks_in_quarter})" if not blackout_ok else f"W{pe.week_in_quarter} allowed (blackouts: {contract.blackout_weeks_in_quarter})",
        },
    ]


def _report_path(filename: str) -> Path:
    """Prefer live data/generated/<filename>, falling back to tracked eval/reports/<filename> on fresh deploys."""
    local = Path(_cfg().data.output_dir) / filename
    if local.exists():
        return local
    fallback = Path("eval/reports") / filename
    return fallback


def _seed_active_state_if_empty(store: AgentSQLiteStore) -> ScenarioState:
    st = store.load_state(ACTIVE_SCENARIO_KEY)
    if st is not None:
        return st

    plans_path = _report_path("phase4_plans.json")
    if not plans_path.exists():
        empty = ScenarioState(scenario_id=ACTIVE_SCENARIO_KEY, request_text="No plan generated yet.")
        store.save_state(empty)
        return empty

    raw_plans = json.loads(plans_path.read_text(encoding="utf-8"))
    contracts = _effective_contracts(store)
    all_events = [
        PlannedEvent.model_validate(ev)
        for p in raw_plans.values()
        for ev in p.get("selected_events", [])
    ]
    viols = check_plan(all_events, contracts, require_verified=True)
    plan_hash = compute_plan_hash(raw_plans)
    seeded = ScenarioState(
        scenario_id=ACTIVE_SCENARIO_KEY,
        request_text="Seeded baseline Y4-Q4 plan (Phase 4 optimal calendar)",
        spec=ScenarioSpec(retailers=sorted(raw_plans.keys()), quarter="Y4-Q4"),
        data_snapshot_id="seed-phase4-y4q4",
        freshness_ok=True,
        freshness_note="Loaded saved Y4-Q4 baseline plan (synthetic data).",
        retailer_plans=raw_plans,
        violations=viols,
        loop_count=1,
        plan_hash=plan_hash,
        shadow_mode=_is_shadow_mode(),
    )
    store.save_state(seeded)
    return seeded


_COMP_WEEKS_CACHE: Dict[str, tuple[List[int], str]] = {}


def _get_comp_weeks(ret_id: str) -> tuple[List[int], str]:
    if ret_id not in _COMP_WEEKS_CACHE:
        cfg = _cfg()
        sales_df = load_table("sales_weekly", cfg.data.output_dir)
        origin_week = int(sales_df["week"].max()) + 1 - 13
        for r in cfg.active_retailers():
            _COMP_WEEKS_CACHE[r.id] = infer_competitor_promo_weeks_from_last_year(
                sales_df, origin_week=origin_week, horizon_weeks=13, retailer_id=r.id
            )
        del sales_df
    return _COMP_WEEKS_CACHE.get(ret_id, ([], "No competitor history."))


def _enrich_state_response(st: ScenarioState, store: AgentSQLiteStore) -> Dict[str, Any]:
    cfg = _cfg()
    contracts = _effective_contracts(store)
    overrides = store.list_overrides()
    ovr_by_event: Dict[str, List[Dict[str, Any]]] = {}
    for o in overrides:
        ovr_by_event.setdefault(o.event_id, []).append(o.model_dump())

    new_flavor_set = set(cfg.new_flavor_skus)
    enriched_plans: Dict[str, Any] = {}
    for ret_id, pdict in sorted(st.retailer_plans.items()):
        contract = contracts.get(ret_id)
        if contract is None:
            continue
        # Respect any budget override in the plan itself
        eff_contract = contract.model_copy(
            update={"quarterly_budget_inr": float(pdict.get("budget_inr", contract.quarterly_budget_inr))}
        )
        ret_events_pe = [PlannedEvent.model_validate(ev) for ev in pdict.get("selected_events", [])]
        ev_by_id = {ev["event_id"]: ev for ev in pdict.get("selected_events", [])}
        cand_by_id = {c["candidate_id"]: c for c in pdict.get("selected_candidates", [])}

        enriched_events = []
        for ev_raw in pdict.get("selected_events", []):
            eid = ev_raw["event_id"]
            cand = cand_by_id.get(eid)
            is_nf = ev_raw["sku"] in new_flavor_set
            rule_checks = _evaluate_all_8_rules(ev_raw, ret_events_pe, eff_contract)
            has_violation = any(not r["passed"] for r in rule_checks)
            econ = compute_event_economics_from_prices(
                regular_price=float(ev_raw["regular_price"]),
                wholesale_price=float(ev_raw["wholesale_price"]),
                unit_cost=float(ev_raw["unit_cost"]),
                depth=float(ev_raw["depth"]),
                funding_share=float(ev_raw["funding_share"]),
                baseline_units=float(ev_raw["baseline_units"]),
                promo_units=float(ev_raw["promo_units"]),
                fees=float(ev_raw.get("fees_inr", 0.0)),
                dip_units=float(ev_raw.get("dip_units", 0.0)),
                cannibalization_margin_lost=float(ev_raw.get("cannibalization_margin_lost", 0.0)),
            )
            if cand is None:
                cand_view = {
                    **ev_raw,
                    "candidate_id": eid,
                    "name": ev_raw["sku"],
                    "support_label": "display" if ev_raw.get("display") else ("feature" if ev_raw.get("feature") else "none"),
                    "promo_units_mean": ev_raw["promo_units"],
                    "igp_mean": econ.incremental_gross_profit,
                    "promo_cost_mean": econ.promo_cost,
                    "net_profit_mean": econ.net_profit,
                    "trade_spend": econ.trade_spend,
                    "roi_mean": econ.roi,
                    "intervals": {
                        "units": {"p10": ev_raw["promo_units"] * 0.9, "p50": ev_raw["promo_units"], "p90": ev_raw["promo_units"] * 1.1, "mean": ev_raw["promo_units"], "std": 0.0},
                        "net_profit": {"p10": econ.net_profit - 5000, "p50": econ.net_profit, "p90": econ.net_profit + 5000, "mean": econ.net_profit, "std": 0.0},
                        "roi": {"p10": (econ.roi or 0) - 0.1, "p50": econ.roi or 0, "p90": (econ.roi or 0) + 0.1, "mean": econ.roi or 0, "std": 0.0},
                    },
                }
            else:
                cand_view = dict(cand)
                cand_view["promo_units_mean"] = ev_raw["promo_units"]
                cand_view["depth"] = ev_raw["depth"]
                cand_view["week_in_quarter"] = ev_raw["week_in_quarter"]
                cand_view["igp_mean"] = round(econ.incremental_gross_profit, 2)
                cand_view["promo_cost_mean"] = round(econ.promo_cost, 2)
                cand_view["net_profit_mean"] = round(econ.net_profit, 2)
                cand_view["trade_spend"] = round(econ.trade_spend, 2)
                cand_view["roi_mean"] = round(econ.roi, 4) if econ.roi is not None else None

            enriched_events.append(
                {
                    **cand_view,
                    "event_id": eid,
                    "is_new_flavor": is_nf,
                    "has_violation": has_violation,
                    "rationale": _build_event_rationale(cand_view, is_nf),
                    "rule_checks": rule_checks,
                    "actions_history": ovr_by_event.get(eid, []),
                }
            )

        # Infer last-year competitor promo weeks (cached once to avoid re-reading 250k rows per retailer)
        comp_wks, _ = _get_comp_weeks(ret_id)

        # Compute retailer-level P10/P90 net profit sum (conservative sum for clear display)
        tot_p10 = sum(float(e["intervals"]["net_profit"]["p10"]) for e in enriched_events)
        tot_p90 = sum(float(e["intervals"]["net_profit"]["p90"]) for e in enriched_events)

        enriched_plans[ret_id] = {
            **pdict,
            "budget_inr": eff_contract.quarterly_budget_inr,
            "blackout_weeks": eff_contract.blackout_weeks_in_quarter,
            "allowed_depths": eff_contract.allowed_depths,
            "competitor_promo_weeks_assumed": comp_wks,
            "net_profit_p10_inr": round(tot_p10, 2),
            "net_profit_p90_inr": round(tot_p90, 2),
            "enriched_events": enriched_events,
            "rejected_events": pdict.get("rejected_events", []),
        }

    # Catalog SKUs so Calendar can show a clean grid
    products_df = load_table("products", cfg.data.output_dir)
    catalog = [
        {
            "sku": str(r["sku"]),
            "name": str(r["name"]),
            "category": str(r["category"]),
            "substitute_group": str(r["substitute_group"]),
            "is_new_flavor": str(r["sku"]) in new_flavor_set,
        }
        for _, r in products_df.iterrows()
    ]

    return {
        **st.model_dump(),
        "shadow_mode": _is_shadow_mode(),
        "retailer_plans": enriched_plans,
        "catalog": catalog,
        "new_flavor_skus": cfg.new_flavor_skus,
        "benchmarks": _load_benchmarks_safe(),
    }


def _load_benchmarks_safe() -> Dict[str, Any]:
    p4_path = _report_path("phase4_eval_summary.json")
    ora_path = _report_path("phase4_oracle_benchmark.json")
    res: Dict[str, Any] = {
        "no_promotions_net_profit_inr": 0.0,
        "last_year_net_profit_inr": None,
        "last_year_spend_inr": None,
        "rules_baseline_net_profit_inr": None,
        "rules_baseline_spend_inr": None,
        "oracle_net_profit_inr": None,
        "oracle_spend_inr": None,
        "share_of_oracle_captured": None,
    }
    if p4_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        ct = p4.get("comparison_totals", {})
        res["last_year_net_profit_inr"] = ct.get("last_year_all_ground_truth", {}).get("true_net_profit_inr")
        res["last_year_spend_inr"] = ct.get("last_year_all_ground_truth", {}).get("true_trade_spend_inr")
        res["rules_baseline_net_profit_inr"] = ct.get("rules_baseline_ground_truth", {}).get("true_net_profit_inr")
        res["rules_baseline_spend_inr"] = ct.get("rules_baseline_ground_truth", {}).get("true_trade_spend_inr")
    if ora_path.exists():
        ora = json.loads(ora_path.read_text(encoding="utf-8"))
        res["oracle_net_profit_inr"] = ora.get("oracle_perfect_knowledge_total", {}).get("net_profit_inr")
        res["oracle_spend_inr"] = ora.get("oracle_perfect_knowledge_total", {}).get("trade_spend_inr")
        res["share_of_oracle_captured"] = ora.get("share_of_oracle_profit_captured")
    return res


def _require_manager(role: str) -> None:
    if role.strip().lower() != "manager":
        raise HTTPException(
            status_code=403,
            detail="Forbidden: only the category manager role can approve or write back a plan.",
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health() -> Dict[str, Any]:
    s = _active_llm_settings()
    store = _store()
    st = _seed_active_state_if_empty(store)
    return {
        "status": "ok",
        "synthetic_data": True,
        "llm_provider": s.provider,
        "gemini_configured": bool(s.api_key),
        "model_small": s.model_small if s.provider == "gemini" else "mock",
        "model_main": s.model_main if s.provider == "gemini" else "mock",
        "shadow_mode": _is_shadow_mode(),
        "plan_hash": st.plan_hash,
        "open_violations": len(st.violations),
        "writeback_count": store.count_writebacks(),
    }


class SetLLMProviderRequest(BaseModel):
    provider: str = Field(min_length=1)


@app.post("/api/llm/provider")
def api_set_llm_provider(
    body: SetLLMProviderRequest,
    x_user_name: str = Header(default="demo_user"),
) -> Dict[str, Any]:
    """Switch active runtime LLM mode between offline mock and live Gemini (never touches .env or leaks keys)."""
    global _RUNTIME_LLM_PROVIDER
    choice = body.provider.strip().lower()
    if choice not in ("mock", "gemini"):
        raise HTTPException(status_code=400, detail="provider must be 'mock' or 'gemini'.")
    target_settings = get_llm_settings(provider_override=choice)
    if choice == "gemini" and not target_settings.api_key:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is not configured on the server. Keep mock mode or add it in .env.",
        )
    _RUNTIME_LLM_PROVIDER = choice
    _store().log_audit(
        who=x_user_name,
        tool="set_llm_provider",
        input_obj={"provider": choice},
        result_status="OK",
        latency_ms=0.2,
    )
    return {
        "llm_provider": target_settings.provider,
        "gemini_configured": bool(target_settings.api_key),
        "model_small": target_settings.model_small if target_settings.provider == "gemini" else "mock",
        "model_main": target_settings.model_main if target_settings.provider == "gemini" else "mock",
    }


class ParseIntentRequest(BaseModel):
    request_text: str = Field(min_length=1)


@app.post("/api/plan/parse")
def api_parse_plan(body: ParseIntentRequest) -> Dict[str, Any]:
    """Step 1 of Plan screen: parse intent into editable ScenarioSpec without running optimizer."""
    client = _client()
    spec = parse_intent(body.request_text, llm_client=client)
    cfg = _cfg()
    assumptions: List[str] = []
    if spec.avoid_competitor_promo_weeks:
        for ret_id in spec.retailers:
            _, msg = _get_comp_weeks(ret_id)
            assumptions.append(f"{ret_id}: {msg}")
    if spec.prioritize_new_flavors:
        assumptions.append(
            f"Soft new-flavour priority bonus (+₹{int(cfg.optimizer.new_flavor_bonus_inr):,}) will be applied to {len(cfg.new_flavor_skus)} configured SKUs."
        )
    return {
        "request_text": body.request_text,
        "spec": spec.model_dump(),
        "assumptions": assumptions,
        "provider": client.settings.provider,
        "new_flavor_skus": cfg.new_flavor_skus,
    }


class RunConfirmedPlanRequest(BaseModel):
    request_text: str = ""
    spec: ScenarioSpec
    inject_fault: Optional[str] = None


@app.post("/api/plan/run")
def api_run_plan(body: RunConfirmedPlanRequest) -> Dict[str, Any]:
    """Step 2 of Plan screen: runs LangGraph ONLY after planner confirms the parsed ScenarioSpec."""
    if body.spec.needs_clarification:
        raise HTTPException(status_code=400, detail=body.spec.clarification_question or "Clarification required before running.")
    if not body.spec.quarter_supported:
        raise HTTPException(status_code=400, detail=body.spec.quarter_note or f"Quarter {body.spec.quarter} is not currently plannable.")

    store = _store()
    base_client = _client()

    # Inject the user-confirmed/edited ScenarioSpec cleanly into orchestrator_parse
    class ConfirmedSpecClient(LLMClient):
        def generate_text(self, prompt, task, mock_fn=None, **kwargs):
            if task == "intent_parsing":
                from backend.llm.client import LLMResponse
                return LLMResponse(
                    text=body.spec.model_dump_json(),
                    model="user-confirmed-spec",
                    provider=base_client.settings.provider,
                    cached=False,
                    latency_ms=0.1,
                )
            return base_client.generate_text(prompt, task, mock_fn=mock_fn, **kwargs)

    wrapped = ConfirmedSpecClient(base_client.settings)
    graph, _ = build_promo_planner_graph(
        agent_store=store,
        llm_client=wrapped,
        contracts_override=_effective_contracts(store),
        inject_fault=body.inject_fault,
        n_mc_draws=60,
    )
    init = ScenarioState(
        scenario_id=ACTIVE_SCENARIO_KEY,
        request_text=body.request_text or "Confirmed scenario run",
        shadow_mode=_is_shadow_mode(),
    )
    thread = {"configurable": {"thread_id": f"run-{uuid.uuid4().hex[:8]}"}}
    res = graph.invoke({"state": init.model_dump()}, config=thread)
    st = ScenarioState.model_validate(res["state"])
    del res, graph
    import gc as _gc
    _gc.collect()
    st.approval_token = None
    st.approval_info = None
    st.writeback_result = None
    store.save_state(st)
    return _enrich_state_response(st, store)


@app.get("/api/plan/current")
def api_get_current_plan() -> Dict[str, Any]:
    store = _store()
    st = _seed_active_state_if_empty(store)
    return _enrich_state_response(st, store)


class EventActionRequest(BaseModel):
    retailer: str
    action: str  # "accept" | "edit" | "reject"
    reason_code: str = "planner_review"
    free_text: str = ""
    new_depth: Optional[float] = None
    new_week_in_quarter: Optional[int] = Field(default=None, ge=1, le=13)


@app.post("/api/events/{event_id}/action")
def api_event_action(
    event_id: str,
    body: EventActionRequest,
    x_user_name: str = Header(default="demo_planner"),
) -> Dict[str, Any]:
    if body.action not in ("accept", "edit", "reject"):
        raise HTTPException(status_code=400, detail="action must be accept, edit, or reject")

    store = _store()
    st = _seed_active_state_if_empty(store)
    plan = st.retailer_plans.get(body.retailer)
    if plan is None:
        raise HTTPException(status_code=404, detail=f"Retailer plan {body.retailer} not found")

    events = plan.get("selected_events", [])
    target = next((e for e in events if e["event_id"] == event_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Event {event_id} not found")

    old_hash = st.plan_hash or compute_plan_hash(st.retailer_plans)
    store.save_override(
        OverrideRecord(
            override_id=f"OVR-{uuid.uuid4().hex[:8]}",
            plan_hash=old_hash,
            event_id=event_id,
            retailer=body.retailer,
            sku=str(target["sku"]),
            action=body.action,
            reason_code=body.reason_code,
            free_text=body.free_text,
            actor=x_user_name,
        )
    )

    if body.action == "reject":
        plan["selected_events"] = [e for e in events if e["event_id"] != event_id]
        rej = plan.setdefault("rejected_events", [])
        rej.append({**target, "reject_reason": body.reason_code, "reject_note": body.free_text})
        st.approval_token = None
        st.approval_info = None
    elif body.action == "edit":
        if body.new_depth is not None:
            target["depth"] = float(body.new_depth)
        if body.new_week_in_quarter is not None:
            target["week_in_quarter"] = int(body.new_week_in_quarter)
        st.approval_token = None
        st.approval_info = None

    # Recompute retailer totals & re-run independent constraint checker
    contracts = _effective_contracts(store)
    eff_contracts = {}
    all_pe: List[PlannedEvent] = []
    for rid, pdict in st.retailer_plans.items():
        c = contracts[rid]
        eff_contracts[rid] = c.model_copy(
            update={"quarterly_budget_inr": float(pdict.get("budget_inr", c.quarterly_budget_inr))}
        )
        t_spend = t_igp = t_cost = t_net = 0.0
        for ev in pdict.get("selected_events", []):
            pe = PlannedEvent.model_validate(ev)
            all_pe.append(pe)
            econ = compute_event_economics_from_prices(
                regular_price=pe.regular_price,
                wholesale_price=pe.wholesale_price,
                unit_cost=pe.unit_cost,
                depth=pe.depth,
                funding_share=pe.funding_share,
                baseline_units=pe.baseline_units,
                promo_units=pe.promo_units,
                fees=pe.fees_inr,
                dip_units=pe.dip_units,
                cannibalization_margin_lost=pe.cannibalization_margin_lost,
            )
            t_spend += econ.trade_spend
            t_igp += econ.incremental_gross_profit
            t_cost += econ.promo_cost
            t_net += econ.net_profit
        pdict["trade_spend_inr"] = round(t_spend, 2)
        pdict["expected_igp_inr"] = round(t_igp, 2)
        pdict["expected_promo_cost_inr"] = round(t_cost, 2)
        pdict["expected_net_profit_inr"] = round(t_net, 2)

    st.violations = check_plan(all_pe, eff_contracts, require_verified=True)
    for rid, pdict in st.retailer_plans.items():
        pdict["open_violations"] = [v.model_dump() for v in st.violations if v.retailer == rid]
    st.plan_hash = compute_plan_hash(st.retailer_plans)
    store.save_state(st)
    return _enrich_state_response(st, store)


@app.post("/api/plan/approve")
def api_approve_plan(
    x_user_role: str = Header(default="planner"),
    x_user_name: str = Header(default="demo_user"),
) -> Dict[str, Any]:
    _require_manager(x_user_role)
    store = _store()
    st = _seed_active_state_if_empty(store)
    if st.violations:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot approve plan with {len(st.violations)} open constraint violation(s).",
        )
    plan_hash = compute_plan_hash(st.retailer_plans)
    st.plan_hash = plan_hash
    try:
        tok = issue_approval_token(
            plan_hash=plan_hash,
            approver=x_user_name,
            role="manager",
            open_violations=st.violations,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    st.approval_token = tok
    st.approval_info = {
        "approver": x_user_name,
        "role": "manager",
        "plan_hash": plan_hash,
        "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    store.log_audit(
        who=x_user_name,
        tool="approve_plan",
        input_obj={"plan_hash": plan_hash},
        result_status="APPROVED",
        latency_ms=0.5,
    )
    store.save_state(st)
    return _enrich_state_response(st, store)


@app.post("/api/plan/writeback")
def api_writeback_plan(
    override_shadow: bool = False,
    x_user_role: str = Header(default="planner"),
    x_user_name: str = Header(default="demo_user"),
) -> Dict[str, Any]:
    _require_manager(x_user_role)
    store = _store()
    st = _seed_active_state_if_empty(store)
    effective_shadow = _is_shadow_mode()
    if effective_shadow and override_shadow:
        store.log_audit(
            who=x_user_name,
            tool="override_shadow_demo",
            input_obj={"plan_hash": st.plan_hash, "override_shadow": True},
            result_status="OVERRIDE_DEMO",
            latency_ms=0.2,
            detail="Category manager explicitly overrode shadow mode for mock write-back demo.",
        )
        effective_shadow = False
    try:
        wb = execute_idempotent_writeback(
            retailer_plans=st.retailer_plans,
            open_violations=st.violations,
            approval_token=st.approval_token,
            store=store,
            shadow_mode=effective_shadow,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    st.writeback_result = wb
    store.save_state(st)
    return {"writeback": wb, "state": _enrich_state_response(st, store)}


@app.get("/api/contracts")
def api_list_contracts() -> Dict[str, Any]:
    cfg = _cfg()
    store = _store()
    contracts = _effective_contracts(store)
    pdf_dir = Path(cfg.data.contracts_dir)
    pdfs = sorted(p.name for p in pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    return {
        "contracts": {k: v.model_dump() for k, v in sorted(contracts.items())},
        "available_pdfs": pdfs,
    }


@app.post("/api/contracts/upload")
async def api_upload_contract(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    data = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        tf.write(data)
        tmp_path = Path(tf.name)
    try:
        extracted = extract_contract_from_pdf(tmp_path, llm_client=_client())
        extracted.source_file = file.filename
        extracted.verified = False
        return {"extracted": extracted.model_dump()}
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not extract contract terms from '{file.filename}': {exc}",
        ) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/contracts/{retailer_id}/verify")
def api_verify_contract(
    retailer_id: str,
    terms: ContractTerms,
    x_user_name: str = Header(default="demo_user"),
) -> Dict[str, Any]:
    store = _store()
    verified_terms = terms.model_copy(update={"retailer_id": retailer_id, "verified": True})
    store.save_verified_contract(retailer_id, verified_terms.model_dump(), verified_by=x_user_name)
    store.log_audit(
        who=x_user_name,
        tool="verify_contract",
        input_obj={"retailer_id": retailer_id},
        result_status="OK",
        latency_ms=0.5,
    )
    return {"contract": verified_terms.model_dump()}


@app.get("/api/quality")
def api_quality() -> Dict[str, Any]:
    cfg = _cfg()
    out_dir = Path(cfg.data.output_dir)
    store = _store()
    st = _seed_active_state_if_empty(store)

    p3_path = _report_path("phase3_backtest_summary.json")
    p4_path = _report_path("phase4_eval_summary.json")
    ora_path = _report_path("phase4_oracle_benchmark.json")
    demo_path = _report_path("phase6_demo_truth_report.json")
    p3 = json.loads(p3_path.read_text(encoding="utf-8")) if p3_path.exists() else {}
    p4 = json.loads(p4_path.read_text(encoding="utf-8")) if p4_path.exists() else {}
    ora = json.loads(ora_path.read_text(encoding="utf-8")) if ora_path.exists() else {}
    demo_t = json.loads(demo_path.read_text(encoding="utf-8")) if demo_path.exists() else {}

    sku_cal_path = _report_path("phase3_sku_calibration.csv")
    sku_cal = pd.read_csv(sku_cal_path).head(15).to_dict(orient="records") if sku_cal_path.exists() else []

    live_genai = json.loads(Path("eval/genai/live_eval_report.json").read_text(encoding="utf-8")) if Path("eval/genai/live_eval_report.json").exists() else {}
    new10 = json.loads(Path("eval/genai/new_10_intents_report.json").read_text(encoding="utf-8")) if Path("eval/genai/new_10_intents_report.json").exists() else {}
    narr_rerun = json.loads(Path("eval/genai/live_narrative_rerun.json").read_text(encoding="utf-8")) if Path("eval/genai/live_narrative_rerun.json").exists() else {}

    # Compute narrative rerun fallback counts strictly from report file
    narr_total = 0
    narr_fallbacks = 0
    for rinfo in narr_rerun.values():
        if isinstance(rinfo, dict):
            if "summary_fallback" in rinfo:
                narr_total += 1
                narr_fallbacks += int(bool(rinfo["summary_fallback"]))
            if "pitch_fallback" in rinfo:
                narr_total += 1
                narr_fallbacks += int(bool(rinfo["pitch_fallback"]))

    # Compute optimizer ground-truth IGP and trade spend sums strictly from phase4_eval_summary.json
    p4_by_ret = p4.get("full_budget_by_retailer", {})
    opt_igp_truth = (
        round(sum(float(v.get("ground_truth", {}).get("true_igp_inr", 0.0)) for v in p4_by_ret.values()), 2)
        if p4_by_ret else None
    )
    opt_spend_truth = (
        round(sum(float(v.get("ground_truth", {}).get("true_trade_spend_inr", 0.0)) for v in p4_by_ret.values()), 2)
        if p4_by_ret else None
    )
    ly_gt = p4.get("comparison_totals", {}).get("last_year_all_ground_truth", {})
    ly_igp_truth = ly_gt.get("true_igp_inr")
    ly_spend_truth = ly_gt.get("true_trade_spend_inr")
    igp_delta_vs_ly = (
        round(opt_igp_truth - float(ly_igp_truth), 2)
        if opt_igp_truth is not None and ly_igp_truth is not None else None
    )

    my20 = live_genai.get("my_intents_20_live", {})
    my20_label = (
        f"{my20.get('exact_match_strict')}/{my20.get('n_intents')} "
        f"({round(float(my20.get('exact_match_strict_rate', 0.0)) * 100):.0f}% strict, "
        f"{my20.get('exact_match_quarter_normalized')}/{my20.get('n_intents')} q-norm)"
        if my20.get("n_intents") else None
    )

    # Real UI clicks ONLY for acceptance rate
    overrides = store.list_overrides()
    n_accept = sum(1 for o in overrides if o.action == "accept")
    n_reject = sum(1 for o in overrides if o.action == "reject")
    n_edit = sum(1 for o in overrides if o.action == "edit")
    n_clicks = n_accept + n_reject + n_edit
    acceptance_rate = (n_accept / n_clicks) if n_clicks > 0 else None

    # Pipeline runtime ONLY for cycle time
    runtime_s = sum(float(t.latency_ms) for t in st.trace) / 1000.0 if st.trace else 0.0

    # LLM cost log summary
    llm_log = Path("logs/llm_calls.jsonl")
    llm_stats: Dict[str, Any] = {"total_calls": 0, "est_cost_usd": 0.0, "avg_latency_ms": 0.0, "cached_hits": 0}
    if llm_log.exists():
        rows = [json.loads(ln) for ln in llm_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if rows:
            llm_stats = {
                "total_calls": len(rows),
                "est_cost_usd": round(sum(float(r.get("estimated_cost_usd", 0.0)) for r in rows), 5),
                "avg_latency_ms": round(sum(float(r.get("latency_ms", 0.0)) for r in rows) / len(rows), 1),
                "cached_hits": sum(1 for r in rows if r.get("cached")),
            }

    audit_rows = store.list_audit(200)
    tool_errors = sum(1 for r in audit_rows if r["result_status"] in ("ERROR", "DENIED"))

    return {
        "metrics_vs_targets": {
            "promo_wape_beats_planner_pts": p3.get("metrics", {}).get("promo_wape_beats_planner_points"),
            "promo_wape_model": p3.get("metrics", {}).get("promo_wape_model"),
            "promo_wape_planner": p3.get("metrics", {}).get("promo_wape_planner"),
            "promo_wape_naive": p3.get("metrics", {}).get("promo_wape_seasonal_naive"),
            "coverage_p10_p90_promo": p3.get("metrics", {}).get("coverage_p10_p90_promo"),
            "coverage_p10_p90_all": p3.get("metrics", {}).get("coverage_p10_p90_all"),
            "last_year_igp_truth_inr": ly_igp_truth,
            "last_year_spend_truth_inr": ly_spend_truth,
            "optimizer_igp_truth_inr": opt_igp_truth,
            "optimizer_spend_truth_inr": opt_spend_truth,
            "igp_delta_vs_last_year_truth_inr": igp_delta_vs_ly,
            "equal_spend_met": False,
            "acceptance_rate_demo_clicks": round(acceptance_rate, 4) if acceptance_rate is not None else None,
            "acceptance_label": "demo data — real UI clicks only",
            "acceptance_counts": {"accept": n_accept, "edit": n_edit, "reject": n_reject, "total": n_clicks},
            "cycle_time_pipeline_seconds": round(runtime_s, 2),
            "cycle_time_label": "pipeline runtime only (full planning cycle needs a pilot)",
            "open_violations_current": len(st.violations),
        },
        "profit_comparison": {
            "no_promotions": 0.0,
            "last_year_truth": ly_gt.get("true_net_profit_inr"),
            "rules_baseline_truth": p4.get("comparison_totals", {}).get("rules_baseline_ground_truth", {}).get("true_net_profit_inr"),
            "optimizer_model_est": p4.get("comparison_totals", {}).get("optimizer_full_budget", {}).get("model_net_profit_inr"),
            "optimizer_truth": p4.get("comparison_totals", {}).get("optimizer_full_budget", {}).get("ground_truth_net_profit_inr"),
            "oracle_truth": ora.get("oracle_perfect_knowledge_total", {}).get("net_profit_inr"),
            "share_of_oracle_captured": ora.get("share_of_oracle_profit_captured"),
            "demo_n_events": demo_t.get("demo_plan_total", {}).get("n_events"),
            "demo_model_net_profit_inr": demo_t.get("demo_plan_total", {}).get("model_net_profit_inr"),
            "demo_117_truth": demo_t.get("demo_plan_total", {}).get("true_net_profit_inr"),
        },
        "backtest_folds": p3.get("folds", []),
        "sku_calibration": sku_cal,
        "genai_evals": {
            "contracts_live_f1": live_genai.get("contracts_live", {}).get("field_level_f1"),
            "rag_live_recall_at_5": live_genai.get("rag_live", {}).get("recall_at_5"),
            "rag_live_abstention": live_genai.get("rag_live", {}).get("abstention_accuracy"),
            "intents_100_live": live_genai.get("intents_100_live", {}).get("exact_match_rate"),
            "my_intents_first_unseen": my20_label,
            "new_10_unseen": new10.get("score"),
            "narrative_live_fallbacks": f"{narr_fallbacks}/{narr_total}" if narr_total else None,
        },
        "genai_sources": {
            "contracts_rag_intents_20": "eval/genai/live_eval_report.json",
            "new_10": "eval/genai/new_10_intents_report.json",
            "narrative_rerun": "eval/genai/live_narrative_rerun.json",
        },
        "monitoring": {
            "freshness_ok": st.freshness_ok,
            "freshness_note": st.freshness_note,
            "audit_rows_total": len(audit_rows),
            "tool_errors_or_denied": tool_errors,
            "loop_count_last_run": st.loop_count,
            "llm_stats": llm_stats,
            "writebacks_count": store.count_writebacks(),
        },
        "recent_audit": audit_rows[:20],
    }
