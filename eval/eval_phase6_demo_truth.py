"""Evaluate the ground-truth profit of the 117-event Phase 6 demo plan (reporting only).

Does NOT change any model, optimizer, or setting.
Scenario: 'Hold budget, push new flavours, avoid weeks when competitor promotes'.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd

from backend.core.config import load_config
from backend.data.store import load_table
from backend.opt.candidates import (
    ScoredCandidate,
    build_scored_candidates,
    fit_models_for_quarter,
    infer_competitor_promo_weeks_from_last_year,
)
from backend.opt.rules_baseline import contracts_from_config
from backend.opt.solver import solve_with_priority_cost
from eval.eval_phase4_optimizer import _evaluate_plan_ground_truth


def main() -> None:
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.data.output_dir)
    gt_dir = Path(cfg.data.ground_truth_dir)

    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    holidays_df = load_table("holidays", out_dir)
    sales_df = load_table("sales_weekly", out_dir)

    sku_params_df = pd.read_csv(gt_dir / "sku_params.csv")
    sku_ret_elast_df = pd.read_csv(gt_dir / "sku_retailer_elasticities.csv")
    store_mult_df = pd.read_csv(gt_dir / "store_multipliers.csv")
    effects_json = json.loads((gt_dir / "effects.json").read_text(encoding="utf-8"))

    origin_week = int(sales_df["week"].max()) + 1 - 13  # 195 (Y4-Q4)
    contracts = contracts_from_config(cfg, verified=True)
    target_base, uplift_model = fit_models_for_quarter(
        sales_df=sales_df,
        products_df=products_df,
        stores_df=stores_df,
        holidays_df=holidays_df,
        origin_week=origin_week,
        horizon_weeks=13,
        seed=cfg.seed,
    )

    by_ret = {}
    tot_ev = 0
    tot_model_net = tot_true_net = tot_true_spend = tot_true_igp = tot_true_cost = tot_prio_cost = 0.0

    for ret in cfg.active_retailers():
        ret_id = ret.id
        avoid_wks, _ = infer_competitor_promo_weeks_from_last_year(
            sales_df, origin_week=origin_week, horizon_weeks=13, retailer_id=ret_id
        )
        base_cands, _ = build_scored_candidates(
            retailer_id=ret_id,
            contract=contracts[ret_id],
            products_df=products_df,
            target_baseline=target_base,
            uplift_model=uplift_model,
            origin_week=origin_week,
            risk_aversion_lambda=cfg.optimizer.risk_aversion_lambda,
            weeks_to_avoid=avoid_wks,
            n_mc_draws=60,
            seed=cfg.seed,
        )
        prio_cands, _ = build_scored_candidates(
            retailer_id=ret_id,
            contract=contracts[ret_id],
            products_df=products_df,
            target_baseline=target_base,
            uplift_model=uplift_model,
            origin_week=origin_week,
            risk_aversion_lambda=cfg.optimizer.risk_aversion_lambda,
            weeks_to_avoid=avoid_wks,
            priority_skus=cfg.new_flavor_skus,
            priority_bonus_inr=cfg.optimizer.new_flavor_bonus_inr,
            n_mc_draws=60,
            seed=cfg.seed,
        )
        out = solve_with_priority_cost(
            retailer_id=ret_id,
            base_candidates=base_cands,
            prioritized_candidates=prio_cands,
            contract=contracts[ret_id],
            max_check_rounds=cfg.optimizer.max_check_rounds,
            time_limit_seconds=cfg.optimizer.max_solver_seconds,
        )
        plan = out["prioritized_plan"]
        gt = _evaluate_plan_ground_truth(
            plan.selected_candidates, ret_id, products_df, sku_params_df, sku_ret_elast_df, store_mult_df, effects_json
        )
        by_ret[ret_id] = {
            "n_events": len(plan.selected_events),
            "model_net_profit_inr": plan.expected_net_profit_inr,
            "new_flavour_profit_cost_model_inr": out["priority_profit_cost_inr"],
            "ground_truth": gt,
        }
        tot_ev += len(plan.selected_events)
        tot_model_net += plan.expected_net_profit_inr
        tot_true_net += gt["true_net_profit_inr"]
        tot_true_spend += gt["true_trade_spend_inr"]
        tot_true_igp += gt["true_igp_inr"]
        tot_true_cost += gt["true_promo_cost_inr"]
        tot_prio_cost += float(out["priority_profit_cost_inr"])

    report = {
        "note": "REPORTING ONLY — no model or setting changed.",
        "scenario": "Hold budget, push new flavours, avoid weeks when competitor promotes",
        "demo_plan_total": {
            "n_events": tot_ev,
            "model_net_profit_inr": round(tot_model_net, 2),
            "new_flavour_profit_cost_model_inr": round(tot_prio_cost, 2),
            "true_trade_spend_inr": round(tot_true_spend, 2),
            "true_igp_inr": round(tot_true_igp, 2),
            "true_promo_cost_inr": round(tot_true_cost, 2),
            "true_net_profit_inr": round(tot_true_net, 2),
        },
        "no_promotions_total": {
            "n_events": 0,
            "true_trade_spend_inr": 0.0,
            "true_net_profit_inr": 0.0,
        },
        "by_retailer": by_ret,
    }
    (out_dir / "phase6_demo_truth_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
