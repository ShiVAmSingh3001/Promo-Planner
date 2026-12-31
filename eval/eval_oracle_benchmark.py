"""Perfect-knowledge (oracle) benchmark strictly in eval/ for REPORTING ONLY.

Runs the exact same candidate grid, constraints, and OR-Tools MIP optimizer
using true planted values from data/ground_truth/ (zero uncertainty, std=0).
Does NOT modify any model, optimizer, or config.yaml setting.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import pandas as pd

from backend.core.config import load_config
from backend.core.money import compute_event_economics_from_prices, retailer_promo_margin
from backend.data.store import load_table
from backend.ml.intervals import EventForecastIntervals, IntervalSummary
from backend.opt.candidates import SUPPORT_OPTIONS, ScoredCandidate
from backend.opt.rules_baseline import contracts_from_config
from backend.opt.solver import solve_retailer_plan


def _true_baseline(sp: pd.Series, week: int, sum_mult: float, h_lifts: Dict[str, float], trend_py: float) -> float:
    woy = float(week % 52)
    seas = (
        float(sp["seasonality_amp"])
        * math.sin(2.0 * math.pi * (woy - float(sp["seasonality_phase_week"]) + 13.0) / 52.0)
        + (trend_py / 52.0) * float(week)
    )
    return float(sp["base_weekly_units_per_store"]) * math.exp(seas + float(h_lifts.get(str(week), 0.0))) * sum_mult


def _point_iv(val: float) -> IntervalSummary:
    return IntervalSummary(p10=val, p50=val, p90=val, mean=val, std=0.0)


def main() -> None:
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.data.output_dir)
    gt_dir = Path(cfg.data.ground_truth_dir)

    products_df = load_table("products", out_dir)
    sales_df = load_table("sales_weekly", out_dir)
    sku_params_df = pd.read_csv(gt_dir / "sku_params.csv")
    sku_ret_elast_df = pd.read_csv(gt_dir / "sku_retailer_elasticities.csv")
    store_mult_df = pd.read_csv(gt_dir / "store_multipliers.csv")
    effects_json = json.loads((gt_dir / "effects.json").read_text(encoding="utf-8"))

    eff = effects_json["effects"]
    h_lifts = effects_json["holiday_lifts_by_week"]
    mech_lifts = eff["mechanic_log_lift"]
    trend_py = float(eff["trend_per_year"])

    origin_week = int(sales_df["week"].max()) + 1 - 13  # 195 (Y4-Q4)
    contracts = contracts_from_config(cfg, verified=True)
    phase4_summary = json.loads((out_dir / "phase4_eval_summary.json").read_text(encoding="utf-8"))

    sp_map = {str(r["sku"]): r for _, r in sku_params_df.iterrows()}
    prod_map = {str(r["sku"]): r for _, r in products_df.iterrows()}
    sg_members: Dict[str, List[str]] = {}
    for _, r in products_df.iterrows():
        sg_members.setdefault(str(r["substitute_group"]), []).append(str(r["sku"]))

    oracle_by_ret: Dict[str, dict] = {}
    tot_ev = 0
    tot_igp = tot_cost = tot_net = tot_spend = 0.0

    for ret in cfg.active_retailers():
        ret_id = ret.id
        contract = contracts[ret_id]
        ret_stores = store_mult_df[(store_mult_df["retailer"] == ret_id) & (~store_mult_df["is_holdout"])]
        sum_mult = float(ret_stores["store_multiplier"].sum())
        el_map = {
            str(r["sku"]): r
            for _, r in sku_ret_elast_df[sku_ret_elast_df["retailer"] == ret_id].iterrows()
        }

        cands: List[ScoredCandidate] = []
        avoid_set = set(contract.blackout_weeks_in_quarter)
        for sku in sorted(prod_map.keys()):
            p = prod_map[sku]
            sp = sp_map[sku]
            el = el_map[sku]
            reg_p = float(p["regular_price"])
            ws_p = float(p["wholesale_price"])
            cost_p = float(p["unit_cost"])
            sg = str(p["substitute_group"])
            sisters = [s for s in sg_members[sg] if s != sku]

            for wk_in_q in range(1, 14):
                if wk_in_q in avoid_set:
                    continue
                wk = origin_week + wk_in_q - 1
                b_t = _true_baseline(sp, wk, sum_mult, h_lifts, trend_py)
                b1_t = _true_baseline(sp, wk + 1, sum_mult, h_lifts, trend_py)
                b2_t = _true_baseline(sp, wk + 2, sum_mult, h_lifts, trend_py)

                for depth in contract.allowed_depths:
                    if retailer_promo_margin(reg_p, ws_p, depth, contract.funding_share) < contract.margin_floor - 1e-9:
                        continue
                    lpr = math.log(max(1.0 - depth, 0.05))
                    own_price_lift = float(el["true_own_elasticity"]) * lpr
                    dip_t = (
                        b1_t * (1.0 - math.exp(-float(eff["post_promo_dip_lag1_ratio"]) * own_price_lift))
                        + b2_t * (1.0 - math.exp(-float(eff["post_promo_dip_lag2_ratio"]) * own_price_lift))
                    )
                    cannib_t = 0.0
                    for sis in sisters:
                        sis_n = max(1, len(sg_members[sg]) - 1)
                        sis_el = el_map[sis]
                        sis_b = _true_baseline(sp_map[sis], wk, sum_mult, h_lifts, trend_py)
                        sis_log = float(sis_el["true_cross_price_elasticity"]) * (lpr / sis_n)
                        sis_m = float(prod_map[sis]["wholesale_price"]) - float(prod_map[sis]["unit_cost"])
                        cannib_t += max(0.0, sis_b * (1.0 - math.exp(sis_log)) * sis_m)

                    for sup_label, disp, feat in SUPPORT_OPTIONS:
                        fees = disp * contract.display_fee_inr + feat * contract.feature_fee_inr
                        log_lift = (
                            own_price_lift
                            + disp * float(el["true_display_log_lift"])
                            + feat * float(el["true_feature_log_lift"])
                            + float(mech_lifts.get("price_off", 0.0))
                        )
                        u_t = b_t * math.exp(log_lift)
                        econ = compute_event_economics_from_prices(
                            regular_price=reg_p,
                            wholesale_price=ws_p,
                            unit_cost=cost_p,
                            depth=depth,
                            funding_share=contract.funding_share,
                            baseline_units=b_t,
                            promo_units=u_t,
                            fees=fees,
                            dip_units=dip_t,
                            cannibalization_margin_lost=cannib_t,
                        )
                        iv = EventForecastIntervals(
                            units=_point_iv(u_t),
                            incremental_gross_profit=_point_iv(econ.incremental_gross_profit),
                            net_profit=_point_iv(econ.net_profit),
                            roi=_point_iv(econ.roi or 0.0),
                        )
                        cands.append(
                            ScoredCandidate(
                                candidate_id=f"ORACLE-{ret_id}-{sku}-W{wk_in_q:02d}-D{int(round(depth * 100))}-{sup_label[:3].upper()}",
                                retailer=ret_id,
                                sku=sku,
                                name=str(p["name"]),
                                category=str(p["category"]),
                                substitute_group=sg,
                                week=wk,
                                week_in_quarter=wk_in_q,
                                mechanic="price_off",
                                depth=depth,
                                display=disp,
                                feature=feat,
                                support_label=sup_label,
                                regular_price=reg_p,
                                wholesale_price=ws_p,
                                unit_cost=cost_p,
                                funding_share=contract.funding_share,
                                fees_inr=fees,
                                baseline_units=b_t,
                                promo_units_mean=u_t,
                                dip_units=dip_t,
                                cannibalization_margin_lost=cannib_t,
                                igp_mean=econ.incremental_gross_profit,
                                promo_cost_mean=econ.promo_cost,
                                net_profit_mean=econ.net_profit,
                                net_profit_std=0.0,
                                risk_adjusted_score=econ.net_profit,
                                trade_spend=econ.trade_spend,
                                roi_mean=econ.roi,
                                own_elasticity_std=0.0,
                                intervals=iv,
                            )
                        )

        res = solve_retailer_plan(
            retailer_id=ret_id,
            candidates=cands,
            contract=contract,
            max_check_rounds=cfg.optimizer.max_check_rounds,
            time_limit_seconds=cfg.optimizer.max_solver_seconds,
        )
        oracle_by_ret[ret_id] = {
            "status": res.status,
            "n_events": len(res.selected_events),
            "trade_spend_inr": res.trade_spend_inr,
            "igp_inr": res.expected_igp_inr,
            "promo_cost_inr": res.expected_promo_cost_inr,
            "net_profit_inr": res.expected_net_profit_inr,
            "open_violations": len(res.open_violations),
        }
        tot_ev += len(res.selected_events)
        tot_igp += res.expected_igp_inr
        tot_cost += res.expected_promo_cost_inr
        tot_net += res.expected_net_profit_inr
        tot_spend += res.trade_spend_inr

    ours_by_ret = phase4_summary["full_budget_by_retailer"]
    ours_tot_net = float(phase4_summary["comparison_totals"]["optimizer_full_budget"]["ground_truth_net_profit_inr"])
    ours_tot_spend = sum(float(ours_by_ret[r]["ground_truth"]["true_trade_spend_inr"]) for r in ours_by_ret)
    ours_tot_ev = sum(int(ours_by_ret[r]["n_events"]) for r in ours_by_ret)

    report = {
        "quarter": "Y4-Q4",
        "note": "REPORTING ONLY — no model or setting changed.",
        "oracle_perfect_knowledge_total": {
            "n_events": tot_ev,
            "trade_spend_inr": round(tot_spend, 2),
            "igp_inr": round(tot_igp, 2),
            "promo_cost_inr": round(tot_cost, 2),
            "net_profit_inr": round(tot_net, 2),
        },
        "oracle_by_retailer": oracle_by_ret,
        "our_plan_ground_truth_total": {
            "n_events": ours_tot_ev,
            "trade_spend_inr": round(ours_tot_spend, 2),
            "net_profit_inr": round(ours_tot_net, 2),
        },
        "no_promotions_total": {
            "n_events": 0,
            "trade_spend_inr": 0.0,
            "net_profit_inr": 0.0,
        },
        "oracle_minus_ours_inr": round(tot_net - ours_tot_net, 2),
        "share_of_oracle_profit_captured": round(ours_tot_net / tot_net, 4) if tot_net > 0 else None,
    }
    (out_dir / "phase4_oracle_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
