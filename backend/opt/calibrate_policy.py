"""Pre-registered backtest rule for setting optimizer lambda and per-SKU caps.

Rules fixed BEFORE seeing results (see docs/PHASE4_DIAGNOSIS.md):
- Strictly past completed quarters before Y4-Q4: Y3-Q4, Y4-Q1, Y4-Q2, Y4-Q3 (weeks 143-194).
- Never reads data/ground_truth/.
- Lambda grid: [0.0, 0.25, 0.5, 1.0, 1.5, 2.0].
  For each past fold, count an historical event as "picked" if mean - lambda*std > 0,
  and sum the observable realized profit of picked events.
  Choose the lambda with the highest total (the smaller one on a tie).
- SKU cap thresholds:
  Tighten cap from contract max down to 1 event/quarter if:
    1) n_promo_obs < 8 in training < origin_week, OR
    2) past-fold coverage_p10_p90 < 0.65 (with n_past_promo >= 3), OR
    3) past-fold mean_pred_lift_pct - mean_actual_lift_pct > 10.0 (with n_past_promo >= 3).
- Known limitation: history only tests events that planners actually ran.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from backend.core.config import load_config
from backend.core.money import compute_event_economics_from_prices
from backend.data.store import load_table
from backend.ml.intervals import sample_event_intervals
from backend.opt.candidates import fit_models_for_quarter


LAMBDA_GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
PAST_FOLD_ORIGINS = [143, 156, 169, 182]  # Y3-Q4, Y4-Q1, Y4-Q2, Y4-Q3 (strictly < Y4-Q4 origin 195)

MIN_PROMO_OBS_FOR_FULL_CAP = 8
MIN_PAST_EVENTS_FOR_CAL_CHECK = 3
MIN_COVERAGE_THRESHOLD = 0.65
MAX_LIFT_BIAS_PCT_THRESHOLD = 10.0


def run_policy_calibration(config_path: str | Path = "config.yaml") -> Dict[str, object]:
    cfg = load_config(config_path)
    out_dir = Path(cfg.data.output_dir)

    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    holidays_df = load_table("holidays", out_dir)
    sales_df = load_table("sales_weekly", out_dir)
    events_df = load_table("events_history", out_dir)

    treated_stores = set(stores_df.loc[~stores_df["is_holdout"], "store"].tolist())
    obs_wk = (
        sales_df[sales_df["store"].isin(treated_stores)]
        .groupby(["retailer", "sku", "week"], as_index=False)
        .agg(units=("units", "sum"), is_promo=("depth", lambda s: int((s > 0).any())))
    )
    obs_units = obs_wk.set_index(["retailer", "sku", "week"])["units"].to_dict()
    obs_promo = obs_wk.set_index(["retailer", "sku", "week"])["is_promo"].to_dict()

    sub_groups: Dict[str, List[str]] = {}
    prod_map: Dict[str, pd.Series] = {}
    for _, r in products_df.iterrows():
        sku = str(r["sku"])
        sg = str(r["substitute_group"])
        sub_groups.setdefault(sg, []).append(sku)
        prod_map[sku] = r

    records: List[Dict[str, object]] = []
    latest_n_promo_obs: Dict[str, int] = {}

    for origin in PAST_FOLD_ORIGINS:
        end_w = origin + 13
        target_base, uplift_model = fit_models_for_quarter(
            sales_df=sales_df,
            products_df=products_df,
            stores_df=stores_df,
            holidays_df=holidays_df,
            origin_week=origin,
            horizon_weeks=13,
            seed=cfg.seed,
        )
        # Aggregate promo observation counts per SKU across retailers for the latest pre-Y4Q4 fold
        sku_counts: Dict[str, int] = {}
        for (_, sku), cnt in uplift_model.n_promo_obs_by_key.items():
            sku_counts[sku] = sku_counts.get(sku, 0) + int(cnt)
        latest_n_promo_obs = sku_counts

        base_map = target_base.set_index(["retailer", "sku", "week"])["baseline_units"].to_dict()
        fold_events = events_df[(events_df["week"] >= origin) & (events_df["week"] < end_w)].copy()

        for i, ev in enumerate(fold_events.itertuples(index=False)):
            ret = str(ev.retailer)
            sku = str(ev.sku)
            wk = int(ev.week)
            b = float(base_map.get((ret, sku, wk), 0.0))
            if b <= 0.0:
                continue
            b1 = float(base_map.get((ret, sku, wk + 1), b))
            b2 = float(base_map.get((ret, sku, wk + 2), b))

            # Predicted dip & cannibalization from this fold's uplift model (strictly < origin)
            dip1_f, dip2_f = uplift_model.predict_dip_fraction(ret, sku, float(ev.depth))
            dip_pred = b1 * dip1_f + b2 * dip2_f

            sg = str(prod_map[sku]["substitute_group"])
            sisters = [s for s in sub_groups[sg] if s != sku]
            cannib_pred = 0.0
            for sis in sisters:
                sis_n = max(1, len(sub_groups[sg]) - 1)
                sis_b = float(base_map.get((ret, sis, wk), 0.0))
                sis_lf = uplift_model.predict_sister_cannib_fraction(ret, sis, float(ev.depth), sis_n)
                sis_m = float(prod_map[sis]["wholesale_price"]) - float(prod_map[sis]["unit_cost"])
                cannib_pred += max(0.0, sis_b * sis_lf * sis_m)

            x_ev = uplift_model.build_event_feature_vector(
                depth=float(ev.depth),
                display=int(ev.display),
                feature=int(ev.feature),
                mechanic=str(ev.mechanic),
            )
            iv = sample_event_intervals(
                uplift_model=uplift_model,
                retailer=ret,
                sku=sku,
                baseline_units=b,
                x_event=x_ev,
                regular_price=float(ev.regular_price),
                wholesale_price=float(ev.wholesale_price),
                unit_cost=float(ev.unit_cost),
                depth=float(ev.depth),
                funding_share=float(ev.funding_share),
                fees=float(ev.fees_inr),
                dip_units_mean=dip_pred,
                cannib_margin_lost_mean=cannib_pred,
                n_draws=120,
                seed=cfg.seed + origin * 100 + i,
                include_obs_noise=True,
            )

            # Observable realized profit (using actual promo units, fold clean baseline, observable dip)
            dip_obs = 0.0
            for lag, b_lag in [(1, b1), (2, b2)]:
                key_l = (ret, sku, wk + lag)
                if key_l in obs_units and obs_promo.get(key_l, 0) == 0:
                    dip_obs += max(0.0, b_lag - float(obs_units[key_l]))

            realized_econ = compute_event_economics_from_prices(
                regular_price=float(ev.regular_price),
                wholesale_price=float(ev.wholesale_price),
                unit_cost=float(ev.unit_cost),
                depth=float(ev.depth),
                funding_share=float(ev.funding_share),
                baseline_units=b,
                promo_units=float(ev.promo_units_total),
                fees=float(ev.fees_inr),
                dip_units=dip_obs,
                cannibalization_margin_lost=cannib_pred,  # observable model estimate; no ground truth
            )

            actual_u = float(ev.promo_units_total)
            pred_lift_pct = (iv.units.mean - b) / max(b, 1.0) * 100.0
            act_lift_pct = (actual_u - b) / max(b, 1.0) * 100.0
            covered = int(iv.units.p10 <= actual_u <= iv.units.p90)

            records.append(
                {
                    "origin": origin,
                    "event_id": str(ev.event_id),
                    "retailer": ret,
                    "sku": sku,
                    "pred_net_mean": float(iv.net_profit.mean),
                    "pred_net_std": float(iv.net_profit.std),
                    "realized_net_profit": float(realized_econ.net_profit),
                    "pred_lift_pct": pred_lift_pct,
                    "act_lift_pct": act_lift_pct,
                    "covered": covered,
                }
            )

    rec_df = pd.DataFrame(records)

    # Lambda selection per pre-registered rule
    grid_results = []
    best_lambda = LAMBDA_GRID[0]
    best_total = -float("inf")
    for lam in LAMBDA_GRID:
        picked = rec_df[(rec_df["pred_net_mean"] - lam * rec_df["pred_net_std"]) > 0.0]
        total_realized = float(picked["realized_net_profit"].sum())
        n_picked = int(len(picked))
        n_loss = int((picked["realized_net_profit"] <= 0.0).sum()) if n_picked else 0
        grid_results.append(
            {
                "lambda": lam,
                "n_picked": n_picked,
                "n_realized_negative": n_loss,
                "total_pred_net_profit_inr": round(float(picked["pred_net_mean"].sum()), 2),
                "total_realized_net_profit_inr": round(total_realized, 2),
            }
        )
        # Strictly '>' ensures smaller lambda wins on a tie
        if total_realized > best_total:
            best_total = total_realized
            best_lambda = lam

    # SKU cap tightening per pre-registered thresholds
    contract_max = max(r.max_events_per_sku_quarter for r in cfg.active_retailers())
    sku_caps: Dict[str, Dict[str, object]] = {}
    tightened_skus = []
    for sku in sorted(products_df["sku"].astype(str).tolist()):
        grp = rec_df[rec_df["sku"] == sku]
        n_obs = int(latest_n_promo_obs.get(sku, 0))
        n_past = int(len(grp))
        cov = float(grp["covered"].mean()) if n_past > 0 else None
        bias = float((grp["pred_lift_pct"] - grp["act_lift_pct"]).mean()) if n_past > 0 else None

        reasons = []
        if n_obs < MIN_PROMO_OBS_FOR_FULL_CAP:
            reasons.append(f"n_promo_obs={n_obs}<{MIN_PROMO_OBS_FOR_FULL_CAP}")
        if n_past >= MIN_PAST_EVENTS_FOR_CAL_CHECK and cov is not None and cov < MIN_COVERAGE_THRESHOLD:
            reasons.append(f"coverage={cov:.2f}<{MIN_COVERAGE_THRESHOLD}")
        if n_past >= MIN_PAST_EVENTS_FOR_CAL_CHECK and bias is not None and bias > MAX_LIFT_BIAS_PCT_THRESHOLD:
            reasons.append(f"lift_bias={bias:+.1f}%>+{MAX_LIFT_BIAS_PCT_THRESHOLD:.0f}%")

        cap = 1 if reasons else contract_max
        if reasons:
            tightened_skus.append(sku)
        sku_caps[sku] = {
            "cap": cap,
            "n_promo_obs": n_obs,
            "n_past_events": n_past,
            "past_coverage": round(cov, 3) if cov is not None else None,
            "past_lift_bias_pct": round(bias, 2) if bias is not None else None,
            "reasons": reasons,
        }

    report = {
        "past_fold_origins": PAST_FOLD_ORIGINS,
        "n_historical_events_scored": int(len(rec_df)),
        "selected_lambda": best_lambda,
        "selected_lambda_realized_profit_inr": round(best_total, 2),
        "lambda_grid_results": grid_results,
        "sku_cap_thresholds": {
            "min_promo_obs_for_full_cap": MIN_PROMO_OBS_FOR_FULL_CAP,
            "min_past_events_for_cal_check": MIN_PAST_EVENTS_FOR_CAL_CHECK,
            "min_coverage_threshold": MIN_COVERAGE_THRESHOLD,
            "max_lift_bias_pct_threshold": MAX_LIFT_BIAS_PCT_THRESHOLD,
        },
        "n_skus_tightened_to_1": len(tightened_skus),
        "tightened_skus": tightened_skus,
        "sku_caps": sku_caps,
        "limitation": "History only tests events that planners actually ran; never-run SKU/week/depth combinations have no realized outcome.",
    }
    (out_dir / "policy_calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_policy_calibration()
    # Print compact view without repeating all 40 unaffected SKU rows
    compact = dict(report)
    compact["sku_caps_tightened_detail"] = {
        s: report["sku_caps"][s] for s in report["tightened_skus"]
    }
    del compact["sku_caps"]
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
