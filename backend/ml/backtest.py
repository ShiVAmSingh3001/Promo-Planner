"""Rolling-origin backtest (4 folds x 13 weeks) for baseline and uplift models.

Reports:
- WAPE on promo weeks: model vs simulated planner estimate vs seasonal naive
- WAPE on non-promo weeks: model vs seasonal naive
- P10-P90 interval coverage (promo and overall)
- Event-level uplift calibration data & SKU-level calibration table
- Causal check: model lift vs treated-vs-holdout difference-in-differences
- Strictly observable data only (never reads data/ground_truth/).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.core.config import load_config
from backend.data.store import load_table
from backend.ml.baseline import (
    aggregate_retailer_sku_week,
    build_baseline_features,
    build_category_maps,
    fit_baseline_model,
)
from backend.ml.intervals import sample_event_intervals
from backend.ml.uplift import (
    FEATURE_NAMES,
    UpliftModel,
    build_uplift_dataset,
    fit_hierarchical_uplift,
)


def compute_wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = float(np.sum(np.abs(actual)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(np.abs(actual - forecast)) / denom)


def _compute_expanding_oof_strict(
    sales_df: pd.DataFrame,
    products_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    min_train_weeks: int = 52,
    block_weeks: int = 13,
    seed: int = 42,
    n_estimators: int = 180,
) -> pd.DataFrame:
    """Compute expanding OOF baseline predictions masking week >= origin for every block."""
    cat_maps = build_category_maps(products_df, stores_df, holidays_df)
    end_w = int(sales_df["week"].max()) + 1
    parts: List[pd.DataFrame] = []

    for origin in range(min_train_weeks, end_w, block_weeks):
        block_end = min(origin + block_weeks, end_w)
        # Strict origin masking: units at week >= origin are NaN before lag/rolling creation
        feat_origin = build_baseline_features(
            sales_df=sales_df,
            products_df=products_df,
            holidays_df=holidays_df,
            forecast_origin_week=origin,
        )
        model = fit_baseline_model(
            feat_df=feat_origin,
            category_maps=cat_maps,
            train_end_week_exclusive=origin,
            seed=seed,
            n_estimators=n_estimators,
        )
        block = feat_origin[(feat_origin["week"] >= origin) & (feat_origin["week"] < block_end)].copy()
        if block.empty:
            continue
        out = block[["week", "retailer", "store", "sku", "units", "is_clean"]].copy()
        out["baseline_pred"] = model.predict(block)
        out["oof_origin"] = origin
        parts.append(out)

    return pd.concat(parts, ignore_index=True)


def run_rolling_backtest(
    config_path: str | Path = "config.yaml",
    n_folds: int = 4,
    fold_weeks: int = 13,
    n_mc_draws: int = 200,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """Run rolling-origin backtest across the final n_folds * fold_weeks."""
    cfg = load_config(config_path)
    out_dir = Path(cfg.data.output_dir)

    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    holidays_df = load_table("holidays", out_dir)
    sales_df = load_table("sales_weekly", out_dir)
    events_df = load_table("events_history", out_dir)
    planner_df = load_table("planner_forecast", out_dir)

    n_weeks = int(sales_df["week"].max()) + 1
    first_test_origin = n_weeks - n_folds * fold_weeks
    origins = [first_test_origin + i * fold_weeks for i in range(n_folds)]

    # Step 1: Strictly masked expanding OOF baseline predictions for weeks >= 52
    oof_store = _compute_expanding_oof_strict(
        sales_df=sales_df,
        products_df=products_df,
        stores_df=stores_df,
        holidays_df=holidays_df,
        min_train_weeks=52,
        block_weeks=fold_weeks,
        seed=cfg.seed,
        n_estimators=180,
    )
    oof_ret_sku = aggregate_retailer_sku_week(oof_store, stores_df, include_holdout=False)

    # Observable retailer-sku-week actuals over treated stores (for seasonal naive & DiD check)
    treated_stores = set(stores_df.loc[~stores_df["is_holdout"], "store"].tolist())
    holdout_stores = set(stores_df.loc[stores_df["is_holdout"], "store"].tolist())

    treated_wk = (
        sales_df[sales_df["store"].isin(treated_stores)]
        .groupby(["retailer", "sku", "week"], as_index=False)
        .agg(
            actual_units=("units", "sum"),
            mean_units=("units", "mean"),
            price=("price", "mean"),
            regular_price=("regular_price", "first"),
            depth=("depth", "max"),
            display=("display", "max"),
            feature=("feature", "max"),
            mechanic=("mechanic", "first"),
        )
    )
    treated_wk = treated_wk.merge(
        products_df[["sku", "category", "substitute_group", "wholesale_price", "unit_cost"]],
        on="sku",
        how="left",
    )
    treated_wk = treated_wk.sort_values(["retailer", "sku", "week"]).reset_index(drop=True)
    # Seasonal naive: actual from exactly 52 weeks earlier
    naive_map = treated_wk.set_index(["retailer", "sku", "week"])["actual_units"].to_dict()

    # Lookup planner forecasts per (retailer, sku, week)
    planner_wk = events_df[["event_id", "retailer", "sku", "week"]].merge(
        planner_df[["event_id", "planner_units_forecast"]], on="event_id", how="inner"
    )
    planner_map = planner_wk.set_index(["retailer", "sku", "week"])["planner_units_forecast"].to_dict()

    # Retailer funding share / fees map
    ret_map = {r.id: r for r in cfg.active_retailers()}

    fold_summaries: List[Dict[str, object]] = []
    all_preds: List[pd.DataFrame] = []
    final_uplift: UpliftModel | None = None

    for fold_idx, origin in enumerate(origins):
        test_end = origin + fold_weeks
        train_base = oof_ret_sku[oof_ret_sku["week"] < origin].copy()
        test_base = oof_ret_sku[(oof_ret_sku["week"] >= origin) & (oof_ret_sku["week"] < test_end)].copy()

        # Fit hierarchical uplift strictly on weeks < origin
        uplift_train_df, comp_ref = build_uplift_dataset(
            sales_df=sales_df,
            stores_df=stores_df,
            products_df=products_df,
            baseline_ret_sku_wk=train_base,
            max_week_exclusive=origin,
            comp_ref_price=None,
        )
        uplift_model = fit_hierarchical_uplift(uplift_train_df, products_df, comp_ref)
        final_uplift = uplift_model

        # Prepare test frame (known planned promos; comp_log_price_ratio=0 and lead1=0 to prevent leakage)
        test_df = treated_wk[(treated_wk["week"] >= origin) & (treated_wk["week"] < test_end)].copy()
        test_df = test_df.merge(
            test_base[["retailer", "sku", "week", "baseline_units"]],
            on=["retailer", "sku", "week"],
            how="inner",
        )

        # Sister SKU mean log_price_ratio from the PLANNED calendar inside the test quarter
        test_df["log_price_ratio"] = np.log(np.maximum(test_df["price"], 0.01) / test_df["regular_price"])
        grp_s = (
            test_df.groupby(["retailer", "substitute_group", "week"], as_index=False)
            .agg(sum_lpr=("log_price_ratio", "sum"), cnt=("log_price_ratio", "count"))
        )
        test_df = test_df.merge(grp_s, on=["retailer", "substitute_group", "week"], how="left")
        denom = (test_df["cnt"] - 1).clip(lower=1)
        test_df["sister_log_price_ratio"] = np.where(
            test_df["cnt"] > 1, (test_df["sum_lpr"] - test_df["log_price_ratio"]) / denom, 0.0
        )

        # Lag1/Lag2 discount logs come from prior known history (<= origin-1 or planned within quarter)
        hist_lpr = treated_wk[treated_wk["week"] < test_end].copy()
        hist_lpr["lpr"] = np.log(np.maximum(hist_lpr["price"], 0.01) / hist_lpr["regular_price"])
        lpr_map = hist_lpr.set_index(["retailer", "sku", "week"])["lpr"].to_dict()

        pred_units = np.zeros(len(test_df), dtype=float)
        p10_units = np.zeros(len(test_df), dtype=float)
        p50_units = np.zeros(len(test_df), dtype=float)
        p90_units = np.zeros(len(test_df), dtype=float)
        naive_units = np.zeros(len(test_df), dtype=float)
        planner_units = np.full(len(test_df), np.nan, dtype=float)

        for i, row in enumerate(test_df.itertuples(index=False)):
            ret = str(row.retailer)
            sku = str(row.sku)
            wk = int(row.week)
            b = float(row.baseline_units)
            lag1_disc = -float(lpr_map.get((ret, sku, wk - 1), 0.0))
            lag2_disc = -float(lpr_map.get((ret, sku, wk - 2), 0.0))
            x = uplift_model.build_event_feature_vector(
                depth=float(row.depth),
                display=int(row.display),
                feature=int(row.feature),
                mechanic=str(row.mechanic),
                sister_log_price_ratio=float(row.sister_log_price_ratio),
                lead1_discount_log=0.0,
                lag1_discount_log=lag1_disc,
                lag2_discount_log=lag2_disc,
                comp_log_price_ratio=0.0,
            )
            log_lift = uplift_model.predict_log_lift(ret, sku, x)
            pred_u = max(0.0, (b + 1.0) * math.exp(float(np.clip(log_lift, -3.0, 3.0))) - 1.0)
            pred_units[i] = pred_u

            # Monte Carlo P10/P50/P90 intervals (posterior beta + resampled residuals)
            ret_cfg = ret_map[ret]
            fees = int(row.display) * ret_cfg.display_fee_inr + int(row.feature) * ret_cfg.feature_fee_inr
            iv = sample_event_intervals(
                uplift_model=uplift_model,
                retailer=ret,
                sku=sku,
                baseline_units=b,
                x_event=x,
                regular_price=float(row.regular_price),
                wholesale_price=float(row.wholesale_price),
                unit_cost=float(row.unit_cost),
                depth=float(row.depth),
                funding_share=ret_cfg.funding_share,
                fees=fees,
                n_draws=n_mc_draws,
                seed=cfg.seed + fold_idx * 10000 + i,
                include_obs_noise=True,
            )
            p10_units[i] = iv.units.p10
            p50_units[i] = iv.units.p50
            p90_units[i] = iv.units.p90

            naive_units[i] = float(naive_map.get((ret, sku, wk - 52), b))
            if (ret, sku, wk) in planner_map:
                planner_units[i] = float(planner_map[(ret, sku, wk)])

        test_df["fold"] = fold_idx + 1
        test_df["train_max_week"] = origin - 1
        test_df["pred_units"] = pred_units
        test_df["p10_units"] = p10_units
        test_df["p50_units"] = p50_units
        test_df["p90_units"] = p90_units
        test_df["naive_units"] = naive_units
        test_df["planner_units"] = planner_units
        test_df["is_promo"] = (test_df["depth"] > 0).astype(int)
        test_df["covered"] = (
            (test_df["actual_units"] >= test_df["p10_units"])
            & (test_df["actual_units"] <= test_df["p90_units"])
        ).astype(int)
        all_preds.append(test_df)

        p_sub = test_df[test_df["is_promo"] == 1]
        np_sub = test_df[test_df["is_promo"] == 0]
        p_plan = p_sub.dropna(subset=["planner_units"])
        fold_summaries.append(
            {
                "fold": fold_idx + 1,
                "train_max_week": origin - 1,
                "test_week_start": origin,
                "test_week_end": test_end - 1,
                "n_promo_rows": int(len(p_sub)),
                "n_non_promo_rows": int(len(np_sub)),
                "promo_wape_model": round(compute_wape(p_sub["actual_units"].to_numpy(), p_sub["pred_units"].to_numpy()), 4),
                "promo_wape_planner": round(compute_wape(p_plan["actual_units"].to_numpy(), p_plan["planner_units"].to_numpy()), 4) if not p_plan.empty else None,
                "promo_wape_naive": round(compute_wape(p_sub["actual_units"].to_numpy(), p_sub["naive_units"].to_numpy()), 4),
                "non_promo_wape_model": round(compute_wape(np_sub["actual_units"].to_numpy(), np_sub["pred_units"].to_numpy()), 4),
                "non_promo_wape_naive": round(compute_wape(np_sub["actual_units"].to_numpy(), np_sub["naive_units"].to_numpy()), 4),
                "coverage_p10_p90_all": round(float(test_df["covered"].mean()), 4),
                "coverage_p10_p90_promo": round(float(p_sub["covered"].mean()), 4) if not p_sub.empty else None,
            }
        )

    pred_all = pd.concat(all_preds, ignore_index=True)
    p_all = pred_all[pred_all["is_promo"] == 1].copy()
    np_all = pred_all[pred_all["is_promo"] == 0].copy()
    p_plan_all = p_all.dropna(subset=["planner_units"])

    # Aggregate metrics across all 4 folds
    promo_wape_model = compute_wape(p_all["actual_units"].to_numpy(), p_all["pred_units"].to_numpy())
    promo_wape_planner = compute_wape(p_plan_all["actual_units"].to_numpy(), p_plan_all["planner_units"].to_numpy())
    promo_wape_naive = compute_wape(p_all["actual_units"].to_numpy(), p_all["naive_units"].to_numpy())
    non_promo_wape_model = compute_wape(np_all["actual_units"].to_numpy(), np_all["pred_units"].to_numpy())
    non_promo_wape_naive = compute_wape(np_all["actual_units"].to_numpy(), np_all["naive_units"].to_numpy())

    # Causal check: treated vs holdout DiD on the backtest window (observable only)
    holdout_wk = (
        sales_df[(sales_df["store"].isin(holdout_stores)) & (sales_df["week"] >= first_test_origin)]
        .groupby(["retailer", "sku", "week"], as_index=False)["units"]
        .mean()
        .rename(columns={"units": "holdout_mean_units"})
    )
    did_df = pred_all.merge(holdout_wk, on=["retailer", "sku", "week"], how="inner")
    did_df["log_th"] = np.log((did_df["mean_units"] + 1.0) / (did_df["holdout_mean_units"] + 1.0))
    did_promo_lift = float(
        did_df.loc[did_df["is_promo"] == 1, "log_th"].mean()
        - did_df.loc[did_df["is_promo"] == 0, "log_th"].mean()
    )
    model_promo_log_lift = float(
        (np.log(p_all["pred_units"] + 1.0) - np.log(p_all["baseline_units"] + 1.0)).mean()
    )

    # SKU-level calibration table (surface overconfident SKUs)
    p_all["pred_lift_pct"] = (p_all["pred_units"] - p_all["baseline_units"]) / p_all["baseline_units"].clip(lower=1.0) * 100.0
    p_all["actual_lift_pct"] = (p_all["actual_units"] - p_all["baseline_units"]) / p_all["baseline_units"].clip(lower=1.0) * 100.0
    sku_cal_rows = []
    for sku, grp in p_all.groupby("sku"):
        sku_wape = compute_wape(grp["actual_units"].to_numpy(), grp["pred_units"].to_numpy())
        mean_pred_l = float(grp["pred_lift_pct"].mean())
        mean_act_l = float(grp["actual_lift_pct"].mean())
        sku_cal_rows.append(
            {
                "sku": str(sku),
                "n_promo_events": int(len(grp)),
                "mean_pred_lift_pct": round(mean_pred_l, 2),
                "mean_actual_lift_pct": round(mean_act_l, 2),
                "lift_bias_pct": round(mean_pred_l - mean_act_l, 2),
                "promo_wape": round(sku_wape, 4),
                "coverage_p10_p90": round(float(grp["covered"].mean()), 4),
            }
        )
    sku_cal_df = pd.DataFrame(sku_cal_rows).sort_values("lift_bias_pct", ascending=False)

    assert final_uplift is not None
    sanity = final_uplift.sanity_checks()

    summary: Dict[str, object] = {
        "n_folds": n_folds,
        "fold_weeks": fold_weeks,
        "backtest_weeks": [int(first_test_origin), int(n_weeks - 1)],
        "metrics": {
            "promo_wape_model": round(promo_wape_model, 4),
            "promo_wape_planner": round(promo_wape_planner, 4),
            "promo_wape_beats_planner_points": round((promo_wape_planner - promo_wape_model) * 100.0, 2),
            "promo_wape_seasonal_naive": round(promo_wape_naive, 4),
            "non_promo_wape_model": round(non_promo_wape_model, 4),
            "non_promo_wape_seasonal_naive": round(non_promo_wape_naive, 4),
            "coverage_p10_p90_all": round(float(pred_all["covered"].mean()), 4),
            "coverage_p10_p90_promo": round(float(p_all["covered"].mean()), 4),
        },
        "causal_check": {
            "did_treated_vs_holdout_log_lift": round(did_promo_lift, 4),
            "model_mean_promo_log_lift": round(model_promo_log_lift, 4),
            "diff_model_minus_did": round(model_promo_log_lift - did_promo_lift, 4),
        },
        "uplift_sanity": sanity,
        "folds": fold_summaries,
        "sku_calibration_top5_overpredicted": sku_cal_df.head(5).to_dict(orient="records"),
    }

    if save_artifacts:
        (out_dir / "phase3_backtest_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        pred_all.to_csv(out_dir / "phase3_backtest_predictions.csv", index=False)
        sku_cal_df.to_csv(out_dir / "phase3_sku_calibration.csv", index=False)
        final_uplift.elasticity_table().to_csv(out_dir / "phase3_elasticity_table.csv", index=False)

    return summary


def main() -> None:
    summary = run_rolling_backtest()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
