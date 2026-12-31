"""Phase 4 evaluation: solve Y4-Q4 per retailer, compare vs last year & rules baseline.

Reports both model estimates and ground-truth expected profits (using true
planted elasticities, dips, and cannibalization from data/ground_truth/).
Lives in eval/ (never in tests/) per AGENTS.md Rule 7.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from backend.core.config import load_config
from backend.core.money import compute_event_economics_from_prices
from backend.data.store import load_table
from backend.opt.candidates import (
    ScoredCandidate,
    build_scored_candidates,
    fit_models_for_quarter,
)
from backend.opt.rules_baseline import contracts_from_config, run_rules_baseline
from backend.opt.solver import RetailerPlanResult, solve_retailer_plan


def _true_baseline_for_week(
    sku_params_row: pd.Series,
    week: int,
    sum_non_holdout_mult: float,
    holiday_lifts: Dict[str, float],
    trend_per_year: float,
) -> float:
    woy = float(week % 52)
    seas = (
        float(sku_params_row["seasonality_amp"])
        * math.sin(2.0 * math.pi * (woy - float(sku_params_row["seasonality_phase_week"]) + 13.0) / 52.0)
        + (trend_per_year / 52.0) * float(week)
    )
    h_lift = float(holiday_lifts.get(str(week), 0.0))
    return float(sku_params_row["base_weekly_units_per_store"]) * math.exp(seas + h_lift) * sum_non_holdout_mult


def _evaluate_plan_ground_truth(
    selected: List[ScoredCandidate],
    retailer_id: str,
    products_df: pd.DataFrame,
    sku_params_df: pd.DataFrame,
    sku_ret_elast_df: pd.DataFrame,
    store_mult_df: pd.DataFrame,
    effects_json: dict,
) -> Dict[str, float]:
    eff = effects_json["effects"]
    holiday_lifts = effects_json["holiday_lifts_by_week"]
    mech_lifts = eff["mechanic_log_lift"]

    ret_stores = store_mult_df[(store_mult_df["retailer"] == retailer_id) & (~store_mult_df["is_holdout"])]
    sum_mult = float(ret_stores["store_multiplier"].sum())

    sp_map = {str(r["sku"]): r for _, r in sku_params_df.iterrows()}
    el_map = {
        str(r["sku"]): r
        for _, r in sku_ret_elast_df[sku_ret_elast_df["retailer"] == retailer_id].iterrows()
    }
    prod_map = {str(r["sku"]): r for _, r in products_df.iterrows()}
    sg_members: Dict[str, List[str]] = {}
    for _, r in products_df.iterrows():
        sg_members.setdefault(str(r["substitute_group"]), []).append(str(r["sku"]))

    tot_igp = tot_cost = tot_net = tot_spend = 0.0
    for c in selected:
        sku = c.sku
        wk = c.week
        sp = sp_map[sku]
        el = el_map[sku]
        b = _true_baseline_for_week(sp, wk, sum_mult, holiday_lifts, float(eff["trend_per_year"]))
        b_plus1 = _true_baseline_for_week(sp, wk + 1, sum_mult, holiday_lifts, float(eff["trend_per_year"]))
        b_plus2 = _true_baseline_for_week(sp, wk + 2, sum_mult, holiday_lifts, float(eff["trend_per_year"]))

        lpr = math.log(max(1.0 - c.depth, 0.05))
        own_price_lift = float(el["true_own_elasticity"]) * lpr
        log_lift = (
            own_price_lift
            + c.display * float(el["true_display_log_lift"])
            + c.feature * float(el["true_feature_log_lift"])
            + float(mech_lifts.get(c.mechanic, 0.0))
        )
        u_true = b * math.exp(log_lift)

        dip1_log = -float(eff["post_promo_dip_lag1_ratio"]) * own_price_lift
        dip2_log = -float(eff["post_promo_dip_lag2_ratio"]) * own_price_lift
        dip_true = b_plus1 * (1.0 - math.exp(dip1_log)) + b_plus2 * (1.0 - math.exp(dip2_log))

        sisters = [s for s in sg_members[c.substitute_group] if s != sku]
        cannib_margin_true = 0.0
        for sis in sisters:
            sis_n = max(1, len(sg_members[c.substitute_group]) - 1)
            sis_el = el_map[sis]
            sis_b = _true_baseline_for_week(sp_map[sis], wk, sum_mult, holiday_lifts, float(eff["trend_per_year"]))
            sis_cannib_log = float(sis_el["true_cross_price_elasticity"]) * (lpr / sis_n)
            sis_lost = sis_b * (1.0 - math.exp(sis_cannib_log))
            sis_margin = float(prod_map[sis]["wholesale_price"]) - float(prod_map[sis]["unit_cost"])
            cannib_margin_true += max(0.0, sis_lost * sis_margin)

        econ = compute_event_economics_from_prices(
            regular_price=c.regular_price,
            wholesale_price=c.wholesale_price,
            unit_cost=c.unit_cost,
            depth=c.depth,
            funding_share=c.funding_share,
            baseline_units=b,
            promo_units=u_true,
            fees=c.fees_inr,
            dip_units=dip_true,
            cannibalization_margin_lost=cannib_margin_true,
        )
        tot_igp += econ.incremental_gross_profit
        tot_cost += econ.promo_cost
        tot_net += econ.net_profit
        tot_spend += econ.trade_spend

    return {
        "n_events": len(selected),
        "true_igp_inr": round(tot_igp, 2),
        "true_promo_cost_inr": round(tot_cost, 2),
        "true_net_profit_inr": round(tot_net, 2),
        "true_trade_spend_inr": round(tot_spend, 2),
    }


def _true_profit_from_history(events_df: pd.DataFrame, events_gt_df: pd.DataFrame, event_ids: set[str]) -> Dict[str, float]:
    sub = events_df[events_df["event_id"].isin(event_ids)].merge(
        events_gt_df, on=["event_id", "week", "retailer", "sku"]
    )
    tot_igp = tot_cost = tot_net = tot_spend = 0.0
    for _, r in sub.iterrows():
        econ = compute_event_economics_from_prices(
            regular_price=float(r["regular_price"]),
            wholesale_price=float(r["wholesale_price"]),
            unit_cost=float(r["unit_cost"]),
            depth=float(r["depth"]),
            funding_share=float(r["funding_share"]),
            baseline_units=float(r["true_baseline_units"]),
            promo_units=float(r["promo_units_total"]),
            fees=float(r["fees_inr"]),
            dip_units=float(r["true_dip_units"]),
            cannibalization_margin_lost=float(r["true_cannib_margin_inr"]),
        )
        tot_igp += econ.incremental_gross_profit
        tot_cost += econ.promo_cost
        tot_net += econ.net_profit
        tot_spend += econ.trade_spend
    return {
        "n_events": len(sub),
        "true_igp_inr": round(tot_igp, 2),
        "true_promo_cost_inr": round(tot_cost, 2),
        "true_net_profit_inr": round(tot_net, 2),
        "true_trade_spend_inr": round(tot_spend, 2),
    }


def main() -> None:
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.data.output_dir)
    gt_dir = Path(cfg.data.ground_truth_dir)

    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    holidays_df = load_table("holidays", out_dir)
    sales_df = load_table("sales_weekly", out_dir)
    events_df = load_table("events_history", out_dir)

    sku_params_df = pd.read_csv(gt_dir / "sku_params.csv")
    sku_ret_elast_df = pd.read_csv(gt_dir / "sku_retailer_elasticities.csv")
    store_mult_df = pd.read_csv(gt_dir / "store_multipliers.csv")
    events_gt_df = pd.read_csv(gt_dir / "events_ground_truth.csv")
    effects_json = json.loads((gt_dir / "effects.json").read_text(encoding="utf-8"))

    # Target quarter: Y4-Q4 (weeks 195..207), trained strictly on weeks < 195
    origin_week = int(sales_df["week"].max()) + 1 - 13
    contracts = contracts_from_config(cfg, verified=True)
    rules_res = run_rules_baseline("config.yaml", source_year=4, source_quarter=4, contracts_by_retailer=contracts)

    target_base, uplift_model = fit_models_for_quarter(
        sales_df=sales_df,
        products_df=products_df,
        stores_df=stores_df,
        holidays_df=holidays_df,
        origin_week=origin_week,
        horizon_weeks=13,
        seed=cfg.seed,
    )

    q_events = events_df[(events_df["year_num"] == 4) & (events_df["quarter_num"] == 4)]
    ly_gt = _true_profit_from_history(events_df, events_gt_df, set(q_events["event_id"].tolist()))
    rules_gt = _true_profit_from_history(events_df, events_gt_df, {e.event_id for e in rules_res.accepted_events})

    full_plans: Dict[str, dict] = {}
    equal_spend_plans: Dict[str, dict] = {}
    saved_plans: Dict[str, dict] = {}
    sku_pick_counts: Dict[str, int] = {}

    tot_full_model = 0.0
    tot_full_gt = 0.0
    tot_full_spend = 0.0
    tot_eq_model = 0.0
    tot_eq_gt = 0.0
    tot_eq_spend = 0.0

    first_cands: List[ScoredCandidate] = []

    for ret in cfg.active_retailers():
        ret_id = ret.id
        cands, f_counts = build_scored_candidates(
            retailer_id=ret_id,
            contract=contracts[ret_id],
            products_df=products_df,
            target_baseline=target_base,
            uplift_model=uplift_model,
            origin_week=origin_week,
            risk_aversion_lambda=cfg.optimizer.risk_aversion_lambda,
            n_mc_draws=100,
            seed=cfg.seed,
        )
        if ret_id == "RET-A":
            first_cands = cands

        # 1. Contract budget solve
        res_full: RetailerPlanResult = solve_retailer_plan(
            retailer_id=ret_id,
            candidates=cands,
            contract=contracts[ret_id],
            max_check_rounds=cfg.optimizer.max_check_rounds,
            time_limit_seconds=cfg.optimizer.max_solver_seconds,
        )
        gt_full = _evaluate_plan_ground_truth(
            res_full.selected_candidates, ret_id, products_df, sku_params_df, sku_ret_elast_df, store_mult_df, effects_json
        )
        full_plans[ret_id] = {
            "status": res_full.status,
            "n_candidates": f_counts["scored"],
            "n_events": len(res_full.selected_events),
            "budget_inr": res_full.budget_inr,
            "model_trade_spend_inr": res_full.trade_spend_inr,
            "model_net_profit_inr": res_full.expected_net_profit_inr,
            "ground_truth": gt_full,
            "open_violations": len(res_full.open_violations),
            "rounds_used": res_full.rounds_used,
            "additivity_check": res_full.additivity_check.model_dump(),
            "runtime_seconds": res_full.runtime_seconds,
        }
        tot_full_model += res_full.expected_net_profit_inr
        tot_full_gt += gt_full["true_net_profit_inr"]
        tot_full_spend += res_full.trade_spend_inr
        saved_plans[ret_id] = res_full.model_dump()

        for c in res_full.selected_candidates:
            sku_pick_counts[c.sku] = sku_pick_counts.get(c.sku, 0) + 1

        # 2. Equal-spend solve matching Phase 2 rules baseline trade spend per retailer
        eq_budget = float(rules_res.by_retailer[ret_id]["trade_spend_inr"])
        res_eq: RetailerPlanResult = solve_retailer_plan(
            retailer_id=ret_id,
            candidates=cands,
            contract=contracts[ret_id],
            max_check_rounds=cfg.optimizer.max_check_rounds,
            time_limit_seconds=cfg.optimizer.max_solver_seconds,
            budget_override_inr=eq_budget,
        )
        gt_eq = _evaluate_plan_ground_truth(
            res_eq.selected_candidates, ret_id, products_df, sku_params_df, sku_ret_elast_df, store_mult_df, effects_json
        )
        equal_spend_plans[ret_id] = {
            "status": res_eq.status,
            "n_events": len(res_eq.selected_events),
            "budget_cap_inr": round(eq_budget, 2),
            "model_trade_spend_inr": res_eq.trade_spend_inr,
            "model_net_profit_inr": res_eq.expected_net_profit_inr,
            "ground_truth": gt_eq,
            "open_violations": len(res_eq.open_violations),
        }
        tot_eq_model += res_eq.expected_net_profit_inr
        tot_eq_gt += gt_eq["true_net_profit_inr"]
        tot_eq_spend += res_eq.trade_spend_inr

    # 3. Demo inject_fault="slot_limit" on RET-A
    fault_res = solve_retailer_plan(
        retailer_id="RET-A",
        candidates=first_cands,
        contract=contracts["RET-A"],
        max_check_rounds=3,
        time_limit_seconds=cfg.optimizer.max_solver_seconds,
        inject_fault="slot_limit",
    )
    fault_trace = [
        {
            "round": r.round_num,
            "n_events": r.n_events,
            "n_violations": len(r.violations),
            "violation_rules": [v.rule_id for v in r.violations][:5],
            "constraints_added": r.constraints_added,
        }
        for r in fault_res.round_history
    ]

    top_picked = sorted(sku_pick_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    report = {
        "target_quarter": "Y4-Q4",
        "origin_week": origin_week,
        "comparison_totals": {
            "last_year_all_ground_truth": ly_gt,
            "rules_baseline_ground_truth": rules_gt,
            "rules_baseline_naive_profit_inr": rules_res.total_net_profit_inr,
            "optimizer_full_budget": {
                "model_trade_spend_inr": round(tot_full_spend, 2),
                "model_net_profit_inr": round(tot_full_model, 2),
                "ground_truth_net_profit_inr": round(tot_full_gt, 2),
            },
            "optimizer_equal_spend_to_rules": {
                "model_trade_spend_inr": round(tot_eq_spend, 2),
                "model_net_profit_inr": round(tot_eq_model, 2),
                "ground_truth_net_profit_inr": round(tot_eq_gt, 2),
                "gt_lift_vs_rules_inr": round(tot_eq_gt - rules_gt["true_net_profit_inr"], 2),
                "gt_lift_vs_last_year_inr": round(tot_eq_gt - ly_gt["true_net_profit_inr"], 2),
            },
        },
        "full_budget_by_retailer": full_plans,
        "equal_spend_by_retailer": equal_spend_plans,
        "top_5_picked_skus_across_retailers": [{"sku": s, "events": n} for s, n in top_picked],
        "inject_fault_demo": {
            "retailer": "RET-A",
            "fault": "slot_limit",
            "rounds_used": fault_res.rounds_used,
            "final_open_violations": len(fault_res.open_violations),
            "trace": fault_trace,
        },
    }

    (out_dir / "phase4_plans.json").write_text(json.dumps(saved_plans, indent=2), encoding="utf-8")
    (out_dir / "phase4_eval_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
