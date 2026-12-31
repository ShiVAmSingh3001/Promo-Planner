"""Phase 6 tests: LangGraph orchestration, permissions, approval token, idempotency, 3-round loop.

Runs 100% offline with LLM_PROVIDER=mock.
Hard rule: tests/ NEVER reads data/ground_truth/.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest

from backend.agents.approval import (
    compute_plan_hash,
    execute_idempotent_writeback,
    issue_approval_token,
    verify_approval_token,
)
from backend.agents.graph import build_promo_planner_graph
from backend.agents.permissions import check_tool_permission
from backend.agents.state import AgentSQLiteStore, OverrideRecord, ScenarioState
from backend.core.constraints import Violation
from backend.llm.client import LLMClient, LLMSettings
from backend.ml.retrain import summarize_override_flags
from backend.opt.candidates import fit_models_for_quarter
from backend.data.store import load_table


def _store(tmp_path: Path) -> AgentSQLiteStore:
    return AgentSQLiteStore(tmp_path / "agent_test.db")


def _sample_plans() -> dict:
    return {
        "RET-A": {
            "selected_events": [
                {
                    "event_id": "E1",
                    "retailer": "RET-A",
                    "sku": "SKU-001",
                    "substitute_group": "SG-01",
                    "week_in_quarter": 6,
                    "mechanic": "price_off",
                    "depth": 0.10,
                    "display": 0,
                    "feature": 0,
                    "regular_price": 51.0,
                    "wholesale_price": 37.5,
                    "unit_cost": 22.0,
                    "funding_share": 0.70,
                    "fees_inr": 0.0,
                    "baseline_units": 1000.0,
                    "promo_units": 1350.0,
                    "dip_units": 80.0,
                    "cannibalization_margin_lost": 0.0,
                }
            ],
            "selected_candidates": [],
            "open_violations": [],
        }
    }


def test_forbidden_tool_call_raises_and_audits(tmp_path: Path):
    store = _store(tmp_path)
    with pytest.raises(PermissionError):
        check_tool_permission("orchestrator", "sql_readonly", audit_store=store)
    with pytest.raises(PermissionError):
        check_tool_permission("narrative", "tpm_writeback", audit_store=store)
    with pytest.raises(PermissionError):
        check_tool_permission("data", "tpm_writeback", audit_store=store)

    audit = store.list_audit()
    assert len(audit) == 3
    assert all(row["result_status"] == "DENIED" for row in audit)


def test_writeback_requires_token(tmp_path: Path):
    store = _store(tmp_path)
    with pytest.raises(PermissionError):
        execute_idempotent_writeback(_sample_plans(), [], approval_token=None, store=store)
    assert store.count_writebacks() == 0


def test_edited_plan_voids_token_and_paise_hash_is_stable():
    plans = _sample_plans()
    h1 = compute_plan_hash(plans)
    # Tiny sub-paisa floating-point noise must NOT change hash
    plans_dust = copy.deepcopy(plans)
    plans_dust["RET-A"]["selected_events"][0]["regular_price"] = 51.0001
    assert compute_plan_hash(plans_dust) == h1

    tok = issue_approval_token(h1, approver="mgr_anita", role="manager", open_violations=[], secret="test-secret")
    assert verify_approval_token(tok, expected_plan_hash=h1, secret="test-secret")["approver"] == "mgr_anita"

    # Real edit (1 rupee / 0.01 depth / 1 unit) MUST void token
    plans_edited = copy.deepcopy(plans)
    plans_edited["RET-A"]["selected_events"][0]["promo_units"] = 1351.0
    h2 = compute_plan_hash(plans_edited)
    assert h2 != h1
    with pytest.raises(PermissionError):
        verify_approval_token(tok, expected_plan_hash=h2, secret="test-secret")


def test_open_violations_and_planner_role_cannot_approve():
    h = compute_plan_hash(_sample_plans())
    viol = Violation(rule_id="BUDGET_EXCEEDED", retailer="RET-A", event_ids=["E1"], message="Over budget.")
    with pytest.raises(ValueError):
        issue_approval_token(h, approver="mgr", role="manager", open_violations=[viol], secret="s")
    with pytest.raises(PermissionError):
        issue_approval_token(h, approver="plnr", role="planner", open_violations=[], secret="s")


def test_duplicate_writeback_is_idempotent(tmp_path: Path):
    store = _store(tmp_path)
    plans = _sample_plans()
    h = compute_plan_hash(plans)
    tok = issue_approval_token(h, approver="mgr_anita", role="manager", open_violations=[], secret="s")

    r1 = execute_idempotent_writeback(plans, [], approval_token=tok, store=store, secret="s")
    r2 = execute_idempotent_writeback(plans, [], approval_token=tok, store=store, secret="s")
    assert r1["status"] == "WRITTEN" and r1["already_written"] is False
    assert r2["status"] == "ALREADY_WRITTEN" and r2["already_written"] is True
    assert store.count_writebacks() == 1


def test_shadow_mode_blocks_writeback(tmp_path: Path):
    store = _store(tmp_path)
    plans = _sample_plans()
    h = compute_plan_hash(plans)
    tok = issue_approval_token(h, approver="mgr", role="manager", open_violations=[], secret="s")
    r = execute_idempotent_writeback(plans, [], approval_token=tok, store=store, shadow_mode=True, secret="s")
    assert r["status"] == "BLOCKED_SHADOW_MODE"
    assert store.count_writebacks() == 0


def test_loop_cap_stops_at_3_rounds_and_lists_violations(tmp_path: Path):
    store = _store(tmp_path)
    client = LLMClient(LLMSettings(provider="mock", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "l.jsonl")))
    sales_df = load_table("sales_weekly", "data/generated")
    products_df = load_table("products", "data/generated")
    stores_df = load_table("stores", "data/generated")
    holidays_df = load_table("holidays", "data/generated")
    pre = fit_models_for_quarter(sales_df, products_df, stores_df, holidays_df, origin_week=195, horizon_weeks=13)

    graph, _ = build_promo_planner_graph(
        agent_store=store,
        llm_client=client,
        force_persistent_violation=True,
        precomputed_models=pre,
        n_mc_draws=25,
    )
    init = ScenarioState(scenario_id="SCN-LOOP", request_text="plan RET-A next quarter, hold budget", max_loops=3)
    thread = {"configurable": {"thread_id": "SCN-LOOP"}}
    res = graph.invoke({"state": init.model_dump()}, config=thread)
    st = ScenarioState.model_validate(res["state"])
    assert st.loop_count == 3
    assert len(st.violations) == 1
    assert st.violations[0].rule_id == "FORCED_PERSISTENT_VIOLATION"


def test_full_langgraph_flow_interrupt_approve_writeback_and_overrides(tmp_path: Path):
    store = _store(tmp_path)
    # Seed a prior override so Insights agent surfaces it and retrain.py flags it
    store.save_override(
        OverrideRecord(
            override_id="OVR-TEST-1",
            plan_hash="prev",
            event_id="OLD-1",
            retailer="RET-A",
            sku="SKU-001",
            action="reject",
            reason_code="stockout_risk",
            free_text="Low warehouse inventory last festive week.",
        )
    )
    flags = summarize_override_flags(store)
    assert flags["n_overrides_total"] == 1
    assert "stockout_risk" in flags["counts_by_reason"]

    client = LLMClient(LLMSettings(provider="mock", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "l.jsonl")))
    sales_df = load_table("sales_weekly", "data/generated")
    products_df = load_table("products", "data/generated")
    stores_df = load_table("stores", "data/generated")
    holidays_df = load_table("holidays", "data/generated")
    pre = fit_models_for_quarter(sales_df, products_df, stores_df, holidays_df, origin_week=195, horizon_weeks=13)

    graph, _ = build_promo_planner_graph(
        agent_store=store,
        llm_client=client,
        precomputed_models=pre,
        n_mc_draws=25,
    )
    init = ScenarioState(scenario_id="SCN-E2E", request_text="RET-A next quarter, hold budget")
    thread = {"configurable": {"thread_id": "SCN-E2E"}}

    # Run until human gate pause (interrupt_before=["writeback"])
    paused = graph.invoke({"state": init.model_dump()}, config=thread)
    st_paused = ScenarioState.model_validate(paused["state"])
    assert st_paused.writeback_result is None
    assert store.count_writebacks() == 0
    assert st_paused.violations == []
    assert "RET-A" in st_paused.retailer_plans
    assert "RET-A" in st_paused.narratives
    assert st_paused.plan_hash is not None

    # Manager approves and resumes graph past human gate
    token = issue_approval_token(
        st_paused.plan_hash, approver="mgr_utsav", role="manager", open_violations=st_paused.violations
    )
    st_paused.approval_token = token
    graph.update_state(thread, {"state": st_paused.model_dump()})
    done = graph.invoke(None, config=thread)
    st_done = ScenarioState.model_validate(done["state"])
    assert st_done.writeback_result is not None
    assert st_done.writeback_result["status"] == "WRITTEN"
    assert store.count_writebacks() == 1


def test_every_scenariospec_field_changes_optimizer_inputs(tmp_path: Path):
    """Prove every ScenarioSpec field reaches and alters what the optimizer receives."""
    from backend.core.config import load_config
    from backend.llm.intent import ScenarioSpec

    cfg = load_config("config.yaml")
    sales_df = load_table("sales_weekly", "data/generated")
    products_df = load_table("products", "data/generated")
    stores_df = load_table("stores", "data/generated")
    holidays_df = load_table("holidays", "data/generated")
    pre = fit_models_for_quarter(sales_df, products_df, stores_df, holidays_df, origin_week=195, horizon_weeks=13)

    def _capture_inputs(spec: ScenarioSpec) -> tuple[dict, ScenarioState]:
        captured = []
        class FixedIntentClient(LLMClient):
            def generate_text(self, prompt, task, mock_fn=None, **kwargs):
                if task == "intent_parsing":
                    from backend.llm.client import LLMResponse
                    return LLMResponse(text=spec.model_dump_json(), model="mock", provider="mock", cached=False, latency_ms=0.1)
                return super().generate_text(prompt, task, mock_fn=mock_fn, **kwargs)

        c = FixedIntentClient(LLMSettings(provider="mock", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "l.jsonl")))
        st_db = _store(tmp_path)
        g, _ = build_promo_planner_graph(
            agent_store=st_db,
            llm_client=c,
            precomputed_models=pre,
            n_mc_draws=20,
            on_optimizer_inputs=lambda d: captured.append(d),
        )
        sid = f"SCN-{abs(hash(spec.model_dump_json())) % 100000}"
        init = ScenarioState(scenario_id=sid, request_text="spec test")
        res = g.invoke({"state": init.model_dump()}, config={"configurable": {"thread_id": sid}})
        return captured[0], ScenarioState.model_validate(res["state"])

    # Baseline all defaults on RET-A only
    base_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"]))
    assert base_in["retailers"] == ["RET-A"]
    assert base_in["prio_skus"] == []

    # 1. retailers subset changes optimizer retailers
    r_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-B", "RET-C"]))
    assert r_in["retailers"] == ["RET-B", "RET-C"]

    # 2. budget_change_pct changes budget passed to optimizer
    b_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"], budget_change_pct=-10.0))
    assert b_in["contracts"]["RET-A"]["quarterly_budget_inr"] == pytest.approx(
        round(base_in["contracts"]["RET-A"]["quarterly_budget_inr"] * 0.90, 2)
    )

    # 3. priority_categories adds category SKUs
    pc_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"], priority_categories=["chips"]))
    chips_skus = set(products_df.loc[products_df["category"] == "chips", "sku"].astype(str))
    assert chips_skus.issubset(set(pc_in["prio_skus"]))

    # 4. priority_skus adds explicit SKU
    ps_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"], priority_skus=["SKU-002"]))
    assert "SKU-002" in ps_in["prio_skus"]

    # 5. prioritize_new_flavors adds configured new_flavor_skus & computes profit cost
    nf_in, nf_st = _capture_inputs(ScenarioSpec(retailers=["RET-A"], prioritize_new_flavors=True))
    assert set(cfg.new_flavor_skus).issubset(set(nf_in["prio_skus"]))
    assert "RET-A" in nf_st.priority_profit_costs

    # 6. avoid_competitor_promo_weeks updates avoid weeks & records assumption
    cp_in, cp_st = _capture_inputs(ScenarioSpec(retailers=["RET-A"], avoid_competitor_promo_weeks=True))
    assert any("competitor promos are unknown" in a.lower() for a in cp_st.assumptions)
    assert set(cp_in["avoid_weeks_by_ret"]["RET-A"]).issuperset(set(base_in["avoid_weeks_by_ret"]["RET-A"]))

    # 7. weeks_to_avoid removes those weeks from candidates
    wa_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"], weeks_to_avoid=[4, 5]))
    assert 4 not in wa_in["prio_cands_weeks"]["RET-A"]
    assert 5 not in wa_in["prio_cands_weeks"]["RET-A"]

    # 8. depth_cap removes deeper discounts from candidates
    dc_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"], depth_cap=0.15))
    assert max(dc_in["prio_cands_depths"]["RET-A"]) <= 0.15 + 1e-6

    # 9. excluded_skus removes excluded SKUs from candidates
    ex_in, _ = _capture_inputs(ScenarioSpec(retailers=["RET-A"], excluded_skus=["SKU-001", "SKU-004"]))
    assert "SKU-001" not in ex_in["prio_cands_skus"]["RET-A"]
    assert "SKU-004" not in ex_in["prio_cands_skus"]["RET-A"]


def test_stop_conditions_halt_before_data_and_optimizer(tmp_path: Path):
    """Clarification, unsupported requests, and unplannable quarters stop immediately."""
    from backend.llm.client import LLMResponse
    from backend.llm.intent import ScenarioSpec

    cases = [
        ("clarify", ScenarioSpec(needs_clarification=True, clarification_question="Which retailer?")),
        ("unsupported_display", ScenarioSpec(retailers=["RET-A"], needs_clarification=True, clarification_question="No display-off setting exists.")),
        ("unsupported_quarter", ScenarioSpec(retailers=["RET-B"], quarter="Q1", quarter_supported=False)),
    ]
    for label, spec in cases:
        class FixedClient(LLMClient):
            def generate_text(self, prompt, task, mock_fn=None, **kwargs):
                return LLMResponse(text=spec.model_dump_json(), model="mock", provider="mock", cached=False, latency_ms=0.1)

        opt_called = []
        store = _store(tmp_path)
        c = FixedClient(LLMSettings(provider="mock", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "l.jsonl")))
        g, _ = build_promo_planner_graph(
            agent_store=store,
            llm_client=c,
            on_optimizer_inputs=lambda d: opt_called.append(d),
        )
        init = ScenarioState(scenario_id=f"HALT-{label}", request_text=label)
        res = g.invoke({"state": init.model_dump()}, config={"configurable": {"thread_id": f"HALT-{label}"}})
        st = ScenarioState.model_validate(res["state"])
        assert st.halted_reason is not None
        assert st.retailer_plans == {}
        assert st.writeback_result is None
        assert opt_called == []
        assert all(t.agent == "orchestrator" for t in st.trace)


def test_inject_fault_loops_between_optimization_and_constraint_nodes(tmp_path: Path):
    """Verify real 2-round loop between split optimization_agent and constraint_agent nodes."""
    store = _store(tmp_path)
    c = LLMClient(LLMSettings(provider="mock", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "l.jsonl")))
    sales_df = load_table("sales_weekly", "data/generated")
    products_df = load_table("products", "data/generated")
    stores_df = load_table("stores", "data/generated")
    holidays_df = load_table("holidays", "data/generated")
    pre = fit_models_for_quarter(sales_df, products_df, stores_df, holidays_df, origin_week=195, horizon_weeks=13)

    g, _ = build_promo_planner_graph(
        agent_store=store,
        llm_client=c,
        inject_fault="slot_limit",
        precomputed_models=pre,
        n_mc_draws=25,
    )
    init = ScenarioState(scenario_id="SCN-FAULT", request_text="RET-A next quarter, hold budget", max_loops=3)
    res = g.invoke({"state": init.model_dump()}, config={"configurable": {"thread_id": "SCN-FAULT"}})
    st = ScenarioState.model_validate(res["state"])

    steps = [t.step for t in st.trace]
    assert steps.count("optimization_agent") == 2
    assert steps.count("constraint_agent") == 2
    assert st.loop_count == 2
    assert st.violations == []

