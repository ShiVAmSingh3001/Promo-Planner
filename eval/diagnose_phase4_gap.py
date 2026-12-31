"""Diagnostic script (eval/ only): decompose the Phase 4 model vs ground-truth profit gap.

Compares model vs truth component-by-component on:
1. All 86 chosen events from Phase 4
2. A fixed-seed random sample of 500 feasible candidates across all 3 retailers

Strictly diagnostic — does not modify any model or optimizer code.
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


def _true_baseline(sp: pd.Series, week: int, sum_mult: float, holiday_lifts: Dict[str, float], trend_py: float) -> float:
    woy = float(week % 52)
    seas = (
        float(sp["seasonality_amp"])
        * math.sin(2.0 * math.pi * (woy - float(sp["seasonality_phase_week"]) + 13.0) / 52.0)
        + (trend_py / 52.0) * float(week)
    )
    h_lift = float(holiday_lifts.get(str(week), 0.0))
    return float(sp["base_weekly_units_per_store"]) * math.exp(seas + h_lift) * sum_mult


def _compare_candidate(
    c: ScoredCandidate,
    sp_map: Dict[str, pd.Series],
    el_map: Dict[str, Dict[str, pd.Series]],
    prod_map: Dict[str, pd.Series],
    sg_members: Dict[str, List[str]],
    sum_mult_map: Dict[str, float],
    effects_json: dict,
) -> Dict[str, float]:
    eff = effects_json["effects"]
    h_lifts = effects_json["holiday_lifts_by_week"]
    mech_lifts = eff["mechanic_log_lift"]
    trend_py = float(eff["trend_per_year"])
    sum_mult = sum_mult_map[c.retailer]
    sp = sp_map[c.sku]
    el = el_map[c.retailer][c.sku]

    b_t = _true_baseline(sp, c.week, sum_mult, h_lifts, trend_py)
    b1_t = _true_baseline(sp, c.week + 1, sum_mult, h_lifts, trend_py)
    b2_t = _true_baseline(sp, c.week + 2, sum_mult, h_lifts, trend_py)

    lpr = math.log(max(1.0 - c.depth, 0.05))
    own_price_lift = float(el["true_own_elasticity"]) * lpr
    log_lift_t = (
        own_price_lift
        + c.display * float(el["true_display_log_lift"])
        + c.feature * float(el["true_feature_log_lift"])
        + float(mech_lifts.get(c.mechanic, 0.0))
    )
    u_t = b_t * math.exp(log_lift_t)

    dip1_log = -float(eff["post_promo_dip_lag1_ratio"]) * own_price_lift
    dip2_log = -float(eff["post_promo_dip_lag2_ratio"]) * own_price_lift
    dip_t = b1_t * (1.0 - math.exp(dip1_log)) + b2_t * (1.0 - math.exp(dip2_log))

    sisters = [s for s in sg_members[c.substitute_group] if s != c.sku]
    cannib_t = 0.0
    for sis in sisters:
        sis_n = max(1, len(sg_members[c.substitute_group]) - 1)
        sis_el = el_map[c.retailer][sis]
        sis_b = _true_baseline(sp_map[sis], c.week, sum_mult, h_lifts, trend_py)
        sis_log = float(sis_el["true_cross_price_elasticity"]) * (lpr / sis_n)
        sis_lost = sis_b * (1.0 - math.exp(sis_log))
        sis_m = float(prod_map[sis]["wholesale_price"]) - float(prod_map[sis]["unit_cost"])
        cannib_t += max(0.0, sis_lost * sis_m)

    m = c.wholesale_price - c.unit_cost
    f = c.funding_share * c.depth * c.regular_price

    econ_t = compute_event_economics_from_prices(
        regular_price=c.regular_price,
        wholesale_price=c.wholesale_price,
        unit_cost=c.unit_cost,
        depth=c.depth,
        funding_share=c.funding_share,
        baseline_units=b_t,
        promo_units=u_t,
        fees=c.fees_inr,
        dip_units=dip_t,
        cannibalization_margin_lost=cannib_t,
    )

    return {
        "retailer": c.retailer,
        "sku": c.sku,
        "week": c.week,
        "week_in_quarter": c.week_in_quarter,
        "is_holiday": int(str(c.week) in h_lifts),
        "depth": c.depth,
        "support": c.support_label,
        "b_model": c.baseline_units,
        "b_true": b_t,
        "b_diff": c.baseline_units - b_t,
        "u_model": c.promo_units_mean,
        "u_true": u_t,
        "u_diff": c.promo_units_mean - u_t,
        "uplift_model": c.promo_units_mean - c.baseline_units,
        "uplift_true": u_t - b_t,
        "uplift_diff": (c.promo_units_mean - c.baseline_units) - (u_t - b_t),
        "dip_units_model": c.dip_units,
        "dip_units_true": dip_t,
        "dip_cost_model": c.dip_units * m,
        "dip_cost_true": dip_t * m,
        "dip_cost_diff": (c.dip_units - dip_t) * m,
        "base_fund_model": c.baseline_units * f,
        "base_fund_true": b_t * f,
        "base_fund_diff": (c.baseline_units - b_t) * f,
        "cannib_model": c.cannibalization_margin_lost,
        "cannib_true": cannib_t,
        "cannib_diff": c.cannibalization_margin_lost - cannib_t,
        "fees_model": c.fees_inr,
        "fees_true": c.fees_inr,
        "fees_diff": 0.0,
        "igp_model": c.igp_mean,
        "igp_true": econ_t.incremental_gross_profit,
        "igp_diff": c.igp_mean - econ_t.incremental_gross_profit,
        "cost_model": c.promo_cost_mean,
        "cost_true": econ_t.promo_cost,
        "cost_diff": c.promo_cost_mean - econ_t.promo_cost,
        "net_model": c.net_profit_mean,
        "net_true": econ_t.net_profit,
        "net_diff": c.net_profit_mean - econ_t.net_profit,
        "spend_model": c.trade_spend,
        "spend_true": econ_t.trade_spend,
        "spend_diff": c.trade_spend - econ_t.trade_spend,
        "net_std": c.net_profit_std,
        "est_log_lift": math.log((c.promo_units_mean + 1.0) / (c.baseline_units + 1.0)),
        "true_log_lift": log_lift_t,
        "log_lift_diff": math.log((c.promo_units_mean + 1.0) / (c.baseline_units + 1.0)) - log_lift_t,
    }


def _summarize_df(df: pd.DataFrame) -> Dict[str, object]:
    n = len(df)
    sums = {}
    means = {}
    for col in [
        "b_model", "b_true", "b_diff",
        "u_model", "u_true", "u_diff",
        "uplift_model", "uplift_true", "uplift_diff",
        "dip_cost_model", "dip_cost_true", "dip_cost_diff",
        "base_fund_model", "base_fund_true", "base_fund_diff",
        "cannib_model", "cannib_true", "cannib_diff",
        "fees_diff",
        "igp_model", "igp_true", "igp_diff",
        "cost_model", "cost_true", "cost_diff",
        "net_model", "net_true", "net_diff",
        "spend_model", "spend_true", "spend_diff",
    ]:
        sums[col] = round(float(df[col].sum()), 2)
        means[col] = round(float(df[col].mean()), 2)

    return {
        "n": int(n),
        "mean_log_lift_model": round(float(df["est_log_lift"].mean()), 4),
        "mean_log_lift_true": round(float(df["true_log_lift"].mean()), 4),
        "mean_log_lift_diff": round(float(df["log_lift_diff"].mean()), 4),
        "mean_b_pct_err": round(float((df["b_diff"] / df["b_true"].clip(lower=1.0)).mean() * 100.0), 2),
        "mean_u_pct_err": round(float((df["u_diff"] / df["u_true"].clip(lower=1.0)).mean() * 100.0), 2),
        "mean_dip_pct_err": round(float(((df["dip_units_model"] - df["dip_units_true"]) / df["dip_units_true"].clip(lower=1.0)).mean() * 100.0), 2),
        "mean_cannib_pct_err": round(float((df["cannib_diff"] / df["cannib_true"].clip(lower=1.0)).mean() * 100.0), 2),
        "mean_net_diff_inr": means["net_diff"],
        "sums_inr": {
            "baseline_units_diff": sums["b_diff"],
            "promo_units_diff": sums["u_diff"],
            "uplift_units_diff": sums["uplift_diff"],
            "igp_model": sums["igp_model"],
            "igp_true": sums["igp_true"],
            "igp_diff": sums["igp_diff"],
            "base_fund_diff": sums["base_fund_diff"],
            "dip_cost_diff": sums["dip_cost_diff"],
            "cannib_diff": sums["cannib_diff"],
            "fees_diff": sums["fees_diff"],
            "cost_model": sums["cost_model"],
            "cost_true": sums["cost_true"],
            "cost_diff": sums["cost_diff"],
            "net_model": sums["net_model"],
            "net_true": sums["net_true"],
            "net_diff": sums["net_diff"],
            "spend_model": sums["spend_model"],
            "spend_true": sums["spend_true"],
        },
        "check_identity_igp_minus_cost_diff": round(sums["igp_diff"] - sums["cost_diff"] - sums["net_diff"], 4),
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

    plans_raw = json.loads((out_dir / "phase4_plans.json").read_text(encoding="utf-8"))
    chosen_cands: List[ScoredCandidate] = []
    for ret_id, pdict in plans_raw.items():
        for cd in pdict["selected_candidates"]:
            chosen_cands.append(ScoredCandidate.model_validate(cd))

    sp_map = {str(r["sku"]): r for _, r in sku_params_df.iterrows()}
    prod_map = {str(r["sku"]): r for _, r in products_df.iterrows()}
    sg_members: Dict[str, List[str]] = {}
    for _, r in products_df.iterrows():
        sg_members.setdefault(str(r["substitute_group"]), []).append(str(r["sku"]))

    el_map: Dict[str, Dict[str, pd.Series]] = {}
    sum_mult_map: Dict[str, float] = {}
    for ret in cfg.active_retailers():
        ret_id = ret.id
        el_map[ret_id] = {
            str(r["sku"]): r
            for _, r in sku_ret_elast_df[sku_ret_elast_df["retailer"] == ret_id].iterrows()
        }
        rs = store_mult_df[(store_mult_df["retailer"] == ret_id) & (~store_mult_df["is_holdout"])]
        sum_mult_map[ret_id] = float(rs["store_multiplier"].sum())

    # Compare all 86 chosen events
    chosen_rows = [
        _compare_candidate(c, sp_map, el_map, prod_map, sg_members, sum_mult_map, effects_json)
        for c in chosen_cands
    ]
    chosen_df = pd.DataFrame(chosen_rows)

    # Rebuild full candidate pool (unchanged models) and take fixed-seed random sample of 500
    origin_week = int(sales_df["week"].max()) + 1 - 13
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
    all_cands: List[ScoredCandidate] = []
    for ret in cfg.active_retailers():
        cands, _ = build_scored_candidates(
            retailer_id=ret.id,
            contract=contracts[ret.id],
            products_df=products_df,
            target_baseline=target_base,
            uplift_model=uplift_model,
            origin_week=origin_week,
            risk_aversion_lambda=cfg.optimizer.risk_aversion_lambda,
            n_mc_draws=100,
            seed=cfg.seed,
        )
        all_cands.extend(cands)

    rng = np.random.default_rng(2026)
    sample_idxs = rng.choice(len(all_cands), size=500, replace=False)
    sample_rows = [
        _compare_candidate(all_cands[int(i)], sp_map, el_map, prod_map, sg_members, sum_mult_map, effects_json)
        for i in sample_idxs
    ]
    sample_df = pd.DataFrame(sample_rows)

    # Check if there is a systematic difference between chosen_df and ALL candidates (to verify no bug in saved plan)
    all_pos_net = [
        _compare_candidate(c, sp_map, el_map, prod_map, sg_members, sum_mult_map, effects_json)
        for c in all_cands
        if c.net_profit_mean > 0
    ]
    pos_df = pd.DataFrame(all_pos_net)

    # Breakdown chosen events by retailer, holiday flag, and dip/cannib bias
    by_ret = {
        ret_id: _summarize_df(grp) for ret_id, grp in chosen_df.groupby("retailer")
    }
    by_hol = {
        f"is_holiday={h}": _summarize_df(grp) for h, grp in chosen_df.groupby("is_holiday")
    }

    # Check exact dip bug suspicion: compare uplift.py dip formula vs generator.py dip formula!
    # Also check Jensen's inequality E[exp(mu + eps)] = exp(mu + 0.5*sigma^2) vs true exp(mu)!
    # Sample of MC residual mean:
    res_pool = uplift_model.residual_pool
    jensen_ratio = float(np.mean(np.exp(res_pool)))

    # Strategy comparison table (Y4-Q4)
    rules_res = run_rules_baseline("config.yaml", source_year=4, source_quarter=4, contracts_by_retailer=contracts)
    q_events = events_df[(events_df["year_num"] == 4) & (events_df["quarter_num"] == 4)]

    def _hist_gt(event_ids: set[str]) -> Dict[str, float]:
        sub = events_df[events_df["event_id"].isin(event_ids)].merge(
            events_gt_df, on=["event_id", "week", "retailer", "sku"]
        )
        t_igp = t_cost = t_net = t_spend = 0.0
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
            t_igp += econ.incremental_gross_profit
            t_cost += econ.promo_cost
            t_net += econ.net_profit
            t_spend += econ.trade_spend
        return {
            "n_events": len(sub),
            "trade_spend_inr": round(t_spend, 2),
            "igp_inr": round(t_igp, 2),
            "promo_cost_inr": round(t_cost, 2),
            "net_profit_inr": round(t_net, 2),
        }

    # Verify chosen_df dip vs formula detail: print exact ratio of model lag1_dip_coef vs generator ratio * own_elast!
    # In generator: dip_log = -ratio * (own_elast * lpr) = +ratio * own_elast * disc_log
    #   lag1_ratio = 0.32, mean own_elast = -2.126 -> TRUE lag1_dip_coef = -0.680!
    #   lag2_ratio = 0.14, mean own_elast = -2.126 -> TRUE lag2_dip_coef = -0.298!
    est_tbl = uplift_model.elasticity_table()
    merged_el = est_tbl.merge(sku_ret_elast_df, on=["retailer", "sku"])
    true_lag1_coef = merged_el["true_own_elasticity"] * float(effects_json["effects"]["post_promo_dip_lag1_ratio"])
    true_lag2_coef = merged_el["true_own_elasticity"] * float(effects_json["effects"]["post_promo_dip_lag2_ratio"])

    report = {
        "chosen_86_summary": _summarize_df(chosen_df),
        "random_500_candidates_summary": _summarize_df(sample_df),
        "all_model_positive_candidates_summary": _summarize_df(pos_df),
        "chosen_by_retailer": by_ret,
        "chosen_by_holiday": by_hol,
        "jensen_and_coefficient_diagnostics": {
            "mc_residual_pool_mean": round(float(np.mean(res_pool)), 5),
            "mc_residual_pool_std": round(float(np.std(res_pool)), 5),
            "jensen_exp_mean_factor": round(jensen_ratio, 5),
            "uplift_own_elast_est_mean": round(float(merged_el["own_elasticity"].mean()), 4),
            "uplift_own_elast_true_mean": round(float(merged_el["true_own_elasticity"].mean()), 4),
            "display_est_vs_true": [
                round(float(merged_el["display_coef"].mean()), 4),
                round(float(merged_el["true_display_log_lift"].mean()), 4),
            ],
            "feature_est_vs_true": [
                round(float(merged_el["feature_coef"].mean()), 4),
                round(float(merged_el["true_feature_log_lift"].mean()), 4),
            ],
            "cross_price_est_vs_true": [
                round(float(merged_el["cross_price_coef"].mean()), 4),
                round(float(merged_el["true_cross_price_elasticity"].mean()), 4),
            ],
            "lag1_dip_est_vs_true": [
                round(float(merged_el["lag1_dip_coef"].mean()), 4),
                round(float(true_lag1_coef.mean()), 4),
            ],
            "lag2_dip_est_vs_true": [
                round(float(merged_el["lag2_dip_coef"].mean()), 4),
                round(float(true_lag2_coef.mean()), 4),
            ],
        },
        "strategy_comparison_y4_q4": {
            "no_promotions": {
                "n_events": 0,
                "budget_cap_inr": 0.0,
                "trade_spend_inr": 0.0,
                "igp_inr": 0.0,
                "promo_cost_inr": 0.0,
                "net_profit_inr": 0.0,
            },
            "last_year_all_ground_truth": _hist_gt(set(q_events["event_id"].tolist())),
            "rules_baseline_ground_truth": _hist_gt({e.event_id for e in rules_res.accepted_events}),
            "optimizer_ground_truth_capped_at_contract_and_rules": {
                "n_events": int(len(chosen_df)),
                "contract_budget_cap_inr": sum(r.quarterly_budget_inr for r in cfg.active_retailers()),
                "rules_spend_cap_inr": round(rules_res.total_trade_spend_inr, 2),
                "trade_spend_inr": round(float(chosen_df["spend_true"].sum()), 2),
                "igp_inr": round(float(chosen_df["igp_true"].sum()), 2),
                "promo_cost_inr": round(float(chosen_df["cost_true"].sum()), 2),
                "net_profit_inr": round(float(chosen_df["net_true"].sum()), 2),
                "model_net_profit_inr": round(float(chosen_df["net_model"].sum()), 2),
            },
        },
    }

    (out_dir / "phase4_gap_diagnosis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
