"""Phase 8 release gate: 50 offline planning scenarios + all metrics vs targets.

Usage:
    python -m eval.gate

Checks:
1. All 50 deterministic planning scenarios satisfy zero open violations via the
   independent constraint checker (check_plan).
2. Priority-bonus guard: no scenario selects a new-flavour event whose base
   risk-adjusted score (mean - lambda*std) is <= 0.
3. Groundedness & pitch allowlist: planner summary and retailer pitch have zero
   ungrounded numbers and zero internal term leaks across scenarios.
4. Every Case Study 1 success metric is printed honestly against its target
   (including NOT MET / CAPPED and NOT YET MEASURABLE).

Hard rule: never fake or hide a missed target.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from backend.core.config import load_config
from backend.core.constraints import PlannedEvent, check_plan
from backend.data.store import load_table
from backend.llm.client import LLMClient, LLMSettings
from backend.llm.intent import ScenarioSpec
from backend.llm.narrative import (
    PlannerEventFact,
    PlannerSummaryPayload,
    RetailerPitchEvent,
    RetailerPitchPayload,
    generate_planner_summary,
    generate_retailer_pitch,
)
from backend.opt.candidates import (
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
from backend.opt.solver import solve_retailer_plan


def build_50_scenarios() -> List[Dict[str, Any]]:
    """Generate 50 deterministic, varied planning scenarios for offline replay."""
    retailer_sets = [
        ["RET-A"],
        ["RET-B"],
        ["RET-C"],
        ["RET-A", "RET-B"],
        ["RET-A", "RET-C"],
        ["RET-B", "RET-C"],
        ["RET-A", "RET-B", "RET-C"],
    ]
    budget_changes = [-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]
    depth_caps = [None, 0.10, 0.15, 0.20, 0.25]
    avoid_options = [[], [2], [6, 7], [11, 12], [1, 2, 13]]
    excl_options = [[], ["SKU-003"], ["SKU-016", "SKU-021"], ["SKU-007", "SKU-040"]]

    scenarios: List[Dict[str, Any]] = []
    for i in range(50):
        rets = retailer_sets[i % len(retailer_sets)]
        bchg = budget_changes[i % len(budget_changes)]
        dcap = depth_caps[i % len(depth_caps)]
        av = avoid_options[i % len(avoid_options)]
        ex = excl_options[i % len(excl_options)]
        prio_nf = (i % 2 == 1)
        avoid_comp = (i % 3 == 0)
        scenarios.append(
            {
                "id": f"S-{i + 1:02d}",
                "spec": ScenarioSpec(
                    retailers=rets,
                    quarter="Y4-Q4",
                    budget_change_pct=bchg,
                    depth_cap=dcap,
                    weeks_to_avoid=av,
                    excluded_skus=ex,
                    prioritize_new_flavors=prio_nf,
                    avoid_competitor_promo_weeks=avoid_comp,
                ),
            }
        )
    return scenarios


def _load_or_fit_models(cfg, sales_df, products_df, stores_df, holidays_df, origin_week: int):
    out_dir = Path(cfg.data.output_dir)
    max_w = int(sales_df["week"].max())
    snap_id = f"snap-w0-w{max_w}-r{len(sales_df)}"
    cache_key = compute_snapshot_cache_key(
        data_snapshot_id=snap_id,
        origin_week=origin_week,
        horizon_weeks=13,
        seed=cfg.seed,
        model_version=MODEL_VERSION,
    )
    cached = load_forecast_cache(out_dir / "model_cache", cache_key)
    if cached is not None:
        return cached[0], cached[1], True, cache_key
    target_base, uplift_model = fit_models_for_quarter(
        sales_df=sales_df,
        products_df=products_df,
        stores_df=stores_df,
        holidays_df=holidays_df,
        origin_week=origin_week,
        horizon_weeks=13,
        seed=cfg.seed,
    )
    save_forecast_cache(
        out_dir / "model_cache",
        cache_key,
        target_base,
        uplift_model,
        metadata={"snapshot_id": snap_id, "origin_week": origin_week},
    )
    return target_base, uplift_model, False, cache_key


def run_release_gate() -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.data.output_dir)

    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    holidays_df = load_table("holidays", out_dir)
    sales_df = load_table("sales_weekly", out_dir)
    origin_week = int(sales_df["week"].max()) + 1 - 13

    target_base, uplift_model, cache_hit, cache_key = _load_or_fit_models(
        cfg, sales_df, products_df, stores_df, holidays_df, origin_week
    )
    base_contracts = contracts_from_config(cfg, verified=True)
    comp_weeks_cache: Dict[str, List[int]] = {}
    for ret_id in base_contracts:
        wks, _ = infer_competitor_promo_weeks_from_last_year(
            sales_df, origin_week=origin_week, horizon_weeks=13, retailer_id=ret_id
        )
        comp_weeks_cache[ret_id] = wks

    scenarios = build_50_scenarios()
    mock_client = LLMClient(LLMSettings(provider="mock"))

    total_violations = 0
    loss_making_prio_selected = 0
    narrative_ungrounded = 0
    pitch_leaks = 0
    narrative_checked = 0
    scenario_results: List[Dict[str, Any]] = []

    # Pre-score full base candidate grid ONCE per retailer (exact same scores as filtering pre-call,
    # since candidate Monte Carlo seed depends only on retailer/sku/week/depth/support).
    full_cands_by_ret: Dict[str, list] = {}
    for ret_id in base_contracts:
        cands, _ = build_scored_candidates(
            retailer_id=ret_id,
            contract=base_contracts[ret_id],
            products_df=products_df,
            target_baseline=target_base,
            uplift_model=uplift_model,
            origin_week=origin_week,
            risk_aversion_lambda=cfg.optimizer.risk_aversion_lambda,
            n_mc_draws=40,
            seed=cfg.seed,
        )
        full_cands_by_ret[ret_id] = cands

    nf_set = set(cfg.new_flavor_skus)
    lam = cfg.optimizer.risk_aversion_lambda
    bonus = cfg.optimizer.new_flavor_bonus_inr

    for item in scenarios:
        sid = item["id"]
        spec: ScenarioSpec = item["spec"]
        budget_factor = 1.0 + (spec.budget_change_pct / 100.0)
        adj_contracts = {
            r: base_contracts[r].model_copy(
                update={"quarterly_budget_inr": round(base_contracts[r].quarterly_budget_inr * budget_factor, 2)}
            )
            for r in spec.retailers
        }
        all_pe: List[PlannedEvent] = []
        total_net_model = 0.0
        total_spend_model = 0.0
        s_loss_prio = 0

        for ret_id in spec.retailers:
            avoid_set = set(spec.weeks_to_avoid) | (set(comp_weeks_cache[ret_id]) if spec.avoid_competitor_promo_weeks else set())
            excl_set = set(spec.excluded_skus)
            cands = []
            for c in full_cands_by_ret[ret_id]:
                if c.week_in_quarter in avoid_set:
                    continue
                if c.sku in excl_set:
                    continue
                if spec.depth_cap is not None and c.depth > spec.depth_cap + 1e-9:
                    continue
                if spec.prioritize_new_flavors and c.sku in nf_set and bonus > 0.0:
                    base_score = c.intervals.net_profit.mean - lam * c.intervals.net_profit.std
                    if base_score > 0.0:
                        c = c.model_copy(update={"risk_adjusted_score": round(base_score + bonus, 2)})
                cands.append(c)
            plan = solve_retailer_plan(
                retailer_id=ret_id,
                candidates=cands,
                contract=adj_contracts[ret_id],
                max_check_rounds=cfg.optimizer.max_check_rounds,
                time_limit_seconds=cfg.optimizer.max_solver_seconds,
            )
            all_pe.extend(plan.selected_events)
            total_net_model += plan.expected_net_profit_inr
            total_spend_model += plan.trade_spend_inr

            for sc in plan.selected_candidates:
                if sc.sku in cfg.new_flavor_skus and spec.prioritize_new_flavors:
                    base_score = sc.intervals.net_profit.mean - cfg.optimizer.risk_aversion_lambda * sc.intervals.net_profit.std
                    if base_score <= 0.0:
                        s_loss_prio += 1

            # Check narrative groundedness & pitch allowlist on every 5th scenario (10 scenarios)
            if int(sid.split("-")[1]) % 5 == 0 and plan.selected_candidates:
                top_c = sorted(plan.selected_candidates, key=lambda x: -x.net_profit_mean)[:5]
                s_res = generate_planner_summary(
                    PlannerSummaryPayload(
                        retailer=ret_id,
                        quarter=spec.quarter,
                        n_events=len(plan.selected_candidates),
                        budget_inr=plan.budget_inr,
                        total_trade_spend_inr=plan.trade_spend_inr,
                        total_igp_inr=plan.expected_igp_inr,
                        total_promo_cost_inr=plan.expected_promo_cost_inr,
                        total_net_profit_inr=plan.expected_net_profit_inr,
                        open_violations=len(plan.open_violations),
                        top_events=[
                            PlannerEventFact(
                                event_id=c.candidate_id, retailer=ret_id, sku=c.sku,
                                week_in_quarter=c.week_in_quarter, mechanic=c.mechanic,
                                depth=c.depth, trade_spend_inr=c.trade_spend,
                                net_profit_inr=c.net_profit_mean, roi=c.roi_mean,
                                forecast_units=c.promo_units_mean,
                                p10_units=c.intervals.units.p10,
                                p90_units=c.intervals.units.p90,
                            )
                            for c in top_c
                        ],
                        cited_review_ids=[],
                    ),
                    llm_client=mock_client,
                )
                p_res = generate_retailer_pitch(
                    RetailerPitchPayload(
                        retailer=ret_id,
                        quarter=spec.quarter,
                        events=[
                            RetailerPitchEvent(
                                sku=c.sku, week=c.week_in_quarter, mechanic=c.mechanic,
                                depth=c.depth, shelf_price=round(c.regular_price * (1.0 - c.depth), 2),
                                forecast_units=c.promo_units_mean,
                                funding_per_unit=round(c.funding_share * c.depth * c.regular_price, 2),
                            )
                            for c in top_c
                        ],
                    ),
                    llm_client=mock_client,
                )
                narrative_checked += 1
                if not s_res.grounded_100pct or not p_res.grounded_100pct:
                    narrative_ungrounded += 1
                lower_pitch = p_res.text.lower()
                for forbidden in ("unit cost", "wholesale", "margin", "net profit", "igp", "internal roi"):
                    if forbidden in lower_pitch:
                        pitch_leaks += 1

        viols = check_plan(all_pe, adj_contracts, require_verified=True)
        total_violations += len(viols)
        loss_making_prio_selected += s_loss_prio
        scenario_results.append(
            {
                "id": sid,
                "retailers": spec.retailers,
                "budget_change_pct": spec.budget_change_pct,
                "depth_cap": spec.depth_cap,
                "prioritize_new_flavors": spec.prioritize_new_flavors,
                "avoid_competitor_promo_weeks": spec.avoid_competitor_promo_weeks,
                "n_events": len(all_pe),
                "trade_spend_inr": round(total_spend_model, 2),
                "model_net_profit_inr": round(total_net_model, 2),
                "violations": len(viols),
                "loss_making_prio_selected": s_loss_prio,
            }
        )

    # Load saved evaluation artifacts honestly (no hardcoding!)
    p3 = json.loads((out_dir / "phase3_backtest_summary.json").read_text(encoding="utf-8"))
    p4 = json.loads((out_dir / "phase4_eval_summary.json").read_text(encoding="utf-8"))
    ora = json.loads((out_dir / "phase4_oracle_benchmark.json").read_text(encoding="utf-8"))
    demo_t = json.loads((out_dir / "phase6_demo_truth_report.json").read_text(encoding="utf-8"))

    wape_pts = float(p3["metrics"]["promo_wape_beats_planner_points"])
    cov_promo = float(p3["metrics"]["coverage_p10_p90_promo"])
    cov_all = float(p3["metrics"]["coverage_p10_p90_all"])

    ly_gt = p4["comparison_totals"]["last_year_all_ground_truth"]
    opt_gt_net = float(p4["comparison_totals"]["optimizer_full_budget"]["ground_truth_net_profit_inr"])
    opt_igp_truth = round(sum(float(v["ground_truth"]["true_igp_inr"]) for v in p4["full_budget_by_retailer"].values()), 2)
    opt_spend_truth = round(sum(float(v["ground_truth"]["true_trade_spend_inr"]) for v in p4["full_budget_by_retailer"].values()), 2)
    igp_delta = round(opt_igp_truth - float(ly_gt["true_igp_inr"]), 2)
    oracle_net = float(ora["oracle_perfect_knowledge_total"]["net_profit_inr"])
    oracle_share = float(ora["share_of_oracle_profit_captured"])

    elapsed_s = round(time.perf_counter() - t0, 2)

    checks = [
        {"metric": "50 scenarios: open constraint violations", "target": "0", "measured": str(total_violations), "status": "PASS" if total_violations == 0 else "FAIL"},
        {"metric": "50 scenarios: loss-making new-flavour events added by bonus", "target": "0", "measured": str(loss_making_prio_selected), "status": "PASS" if loss_making_prio_selected == 0 else "FAIL"},
        {"metric": "Narrative groundedness (mock replay sample)", "target": "0 ungrounded", "measured": f"{narrative_ungrounded}/{narrative_checked}", "status": "PASS" if narrative_ungrounded == 0 else "FAIL"},
        {"metric": "Retailer pitch internal term leaks", "target": "0", "measured": str(pitch_leaks), "status": "PASS" if pitch_leaks == 0 else "FAIL"},
        {"metric": "Case metric 1: Promo WAPE beats simulated planner", "target": ">= 15.0 pts", "measured": f"+{wape_pts:.2f} pts", "status": "PASS" if wape_pts >= 15.0 else "FAIL"},
        {"metric": "P10-P90 coverage (promo / all)", "target": "~80%", "measured": f"{cov_promo*100:.1f}% / {cov_all*100:.1f}%", "status": "PASS" if 0.70 <= cov_all <= 0.90 else "FAIL"},
        {"metric": "Case metric 2: True IGP vs last year at equal spend", "target": "> ₹0 at equal spend", "measured": f"₹{igp_delta:,.0f} (spend ₹{opt_spend_truth:,.0f} vs LY ₹{float(ly_gt['true_trade_spend_inr']):,.0f})", "status": "NOT MET (CAPPED)"},
        {"metric": "Reporting: True net profit vs last year / no promos", "target": "> LY (-₹15.5L)", "measured": f"₹{opt_gt_net:,.0f} ({oracle_share*100:.1f}% of oracle ₹{oracle_net:,.0f})", "status": "PASS" if opt_gt_net > float(ly_gt["true_net_profit_inr"]) else "FAIL"},
        {"metric": "Reporting: New-flavour demo scenario true net profit", "target": "Reporting only", "measured": f"₹{float(demo_t['demo_plan_total']['true_net_profit_inr']):,.2f} (model ₹{float(demo_t['demo_plan_total']['model_net_profit_inr']):,.0f})", "status": "INFO"},
        {"metric": "Case metric 3: Planner acceptance", "target": ">= 70%", "measured": "demo UI clicks only", "status": "NOT MEASURABLE"},
        {"metric": "Case metric 4: Planning cycle time", "target": "< 1 week", "measured": f"gate runtime {elapsed_s:.1f}s (pipeline only)", "status": "NOT MEASURABLE"},
        {"metric": "Case metric 5: Constraint violations in approved plans", "target": "0", "measured": str(total_violations), "status": "PASS" if total_violations == 0 else "FAIL"},
    ]

    hard_fail = any(c["status"] == "FAIL" for c in checks)
    report = {
        "model_version": MODEL_VERSION,
        "cache_key": cache_key,
        "model_cache_hit": cache_hit,
        "n_scenarios": len(scenarios),
        "runtime_seconds": elapsed_s,
        "hard_gate_passed": not hard_fail,
        "checks": checks,
        "scenarios": scenario_results,
    }
    (out_dir / "release_gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PROMO PLANNER RELEASE GATE (50 offline scenarios) ===")
    print(f"model_version={MODEL_VERSION} | cache_key={cache_key} | cache_hit={cache_hit} | runtime={elapsed_s:.2f}s")
    print(f"{'Metric':<56} {'Target':<20} {'Measured':<40} {'Status'}")
    print("-" * 135)
    for c in checks:
        print(f"{c['metric']:<56} {c['target']:<20} {c['measured']:<40} {c['status']}")
    print("-" * 135)
    print(f"Hard invariants passed: {not hard_fail} (report saved to {out_dir / 'release_gate_report.json'})")
    return report


def main() -> None:
    report = run_release_gate()
    if not report["hard_gate_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
