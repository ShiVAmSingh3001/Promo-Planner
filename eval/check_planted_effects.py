"""Verify every planted synthetic effect using data/ground_truth/.

This script lives in eval/ (never in tests/) per AGENTS.md Rule 7.
It also saves a chart of one SKU's weekly sales with promo weeks marked.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.core.config import load_config
from backend.data.store import load_table


def run_checks(config_path: str = "config.yaml") -> dict:
    cfg = load_config(config_path)
    out_dir = Path(cfg.data.output_dir)
    gt_dir = Path(cfg.data.ground_truth_dir)

    sales = load_table("sales_weekly", out_dir)
    stores = load_table("stores", out_dir)
    products = load_table("products", out_dir)
    events = load_table("events_history", out_dir)

    decomp = pd.read_csv(gt_dir / "sales_decomposition.csv")
    sku_elast = pd.read_csv(gt_dir / "sku_retailer_elasticities.csv")
    events_gt = pd.read_csv(gt_dir / "events_ground_truth.csv")
    effects_json = json.loads((gt_dir / "effects.json").read_text(encoding="utf-8"))

    # 1. Own-price elasticities strictly negative and in realistic range
    own_min = float(sku_elast["true_own_elasticity"].min())
    own_max = float(sku_elast["true_own_elasticity"].max())
    assert own_max < 0.0 and own_min >= -4.0, f"Unexpected elasticity range: [{own_min}, {own_max}]"

    # 2. Promo week sales jump vs true baseline
    promo_rows = decomp[decomp["is_promo"] == 1].copy()
    promo_rows["obs_ratio"] = promo_rows["observed_units"] / promo_rows["true_baseline_units"].clip(lower=1.0)
    mean_promo_lift_pct = (float(promo_rows["obs_ratio"].mean()) - 1.0) * 100.0
    assert mean_promo_lift_pct > 25.0, f"Promo lift too weak: {mean_promo_lift_pct:.1f}%"

    # 3. Display & feature incremental lift visible on promo weeks
    ev_m = events.merge(events_gt, on=["event_id", "week", "retailer", "sku"])
    ev_m["obs_lift"] = np.log((ev_m["promo_units_total"] + 1.0) / (ev_m["true_baseline_units"] + 1.0))
    disp_yes = float(ev_m.loc[ev_m["display"] == 1, "obs_lift"].mean())
    disp_no = float(ev_m.loc[ev_m["display"] == 0, "obs_lift"].mean())
    feat_yes = float(ev_m.loc[ev_m["feature"] == 1, "obs_lift"].mean())
    feat_no = float(ev_m.loc[ev_m["feature"] == 0, "obs_lift"].mean())
    assert disp_yes > disp_no + 0.10, f"Display effect not visible: {disp_yes:.3f} vs {disp_no:.3f}"
    assert feat_yes > feat_no + 0.05, f"Feature effect not visible: {feat_yes:.3f} vs {feat_no:.3f}"

    # 4. Post-promo dip in weeks +1 and +2 (exclude rows that are themselves promo weeks)
    treated_stores = set(stores.loc[~stores["is_holdout"], "store"].tolist())
    holdout_stores = set(stores.loc[stores["is_holdout"], "store"].tolist())

    treated_agg = (
        sales[sales["store"].isin(treated_stores)]
        .groupby(["retailer", "sku", "week"], as_index=False)
        .agg(units=("units", "sum"), is_promo=("depth", lambda s: int((s > 0).any())))
    )
    promo_keys = set(
        zip(
            promo_rows["retailer"].tolist(),
            promo_rows["sku"].tolist(),
            promo_rows["week"].tolist(),
        )
    )
    decomp_lookup = decomp.set_index(["retailer", "sku", "week"])["true_baseline_units"].to_dict()
    obs_lookup = treated_agg.set_index(["retailer", "sku", "week"])["units"].to_dict()

    lag1_ratios, lag2_ratios = [], []
    for (ret, sku, wk) in promo_keys:
        if (ret, sku, wk + 1) not in promo_keys and (ret, sku, wk + 1) in decomp_lookup:
            b1 = decomp_lookup[(ret, sku, wk + 1)]
            if b1 > 0:
                lag1_ratios.append(obs_lookup[(ret, sku, wk + 1)] / b1)
        if (ret, sku, wk + 2) not in promo_keys and (ret, sku, wk + 2) not in {
            (ret, sku, wk + 1)
        } and (ret, sku, wk + 2) in decomp_lookup:
            b2 = decomp_lookup[(ret, sku, wk + 2)]
            if b2 > 0:
                lag2_ratios.append(obs_lookup[(ret, sku, wk + 2)] / b2)

    dip1_pct = (float(np.mean(lag1_ratios)) - 1.0) * 100.0
    dip2_pct = (float(np.mean(lag2_ratios)) - 1.0) * 100.0
    assert dip1_pct < -3.0, f"Lag-1 post-promo dip too weak: {dip1_pct:.2f}%"
    assert dip2_pct < 0.0, f"Lag-2 post-promo dip not negative: {dip2_pct:.2f}%"
    assert dip1_pct < dip2_pct, f"Expected lag-1 dip stronger than lag-2: {dip1_pct:.2f}% vs {dip2_pct:.2f}%"

    # 5. Cannibalization on sister SKUs (non-promo week, non-dip, sister promoted)
    sub_map = products.set_index("sku")["substitute_group"].to_dict()
    cannib_only = decomp[
        (decomp["is_promo"] == 0)
        & (decomp["true_dip_units_lost"] < 0.1)
        & (decomp["true_cannib_units_lost"] > 5.0)
    ]
    cannib_ratio = float((cannib_only["observed_units"] / cannib_only["true_baseline_units"]).mean())
    cannib_pct = (cannib_ratio - 1.0) * 100.0
    assert cannib_pct < -2.0, f"Cannibalization dip too weak: {cannib_pct:.2f}%"

    # 6. Confounding: baseline demand higher on promo weeks than non-promo weeks
    holiday_weeks = set(int(k) for k in effects_json["holiday_lifts_by_week"].keys())
    promo_holiday_rate = float(events["week"].isin(holiday_weeks).mean())
    all_holiday_rate = len(holiday_weeks) / cfg.data.n_weeks
    assert promo_holiday_rate > all_holiday_rate, (
        f"Confounding not visible: promo holiday share {promo_holiday_rate:.3f} <= {all_holiday_rate:.3f}"
    )

    # 7. Holdout store check: average units per store jump on promo weeks only in treated stores
    t_mean = sales[sales["store"].isin(treated_stores)].groupby(["retailer", "sku", "week"])["units"].mean()
    h_mean = sales[sales["store"].isin(holdout_stores)].groupby(["retailer", "sku", "week"])["units"].mean()
    is_p = sales[sales["store"].isin(treated_stores)].groupby(["retailer", "sku", "week"])["depth"].max() > 0
    th_df = pd.DataFrame({"treated": t_mean, "holdout": h_mean, "is_promo": is_p}).dropna()
    th_df["log_diff"] = np.log((th_df["treated"] + 1.0) / (th_df["holdout"] + 1.0))
    did_lift = float(
        th_df.loc[th_df["is_promo"], "log_diff"].mean()
        - th_df.loc[~th_df["is_promo"], "log_diff"].mean()
    )
    assert did_lift > 0.25, f"DiD treated-vs-holdout lift too weak: {did_lift:.3f}"

    # 8. Plot one SKU's weekly sales with promo weeks marked
    chart_path = _plot_sample_sku(sales, stores, products, decomp, Path("eval/phase1_sku_sales_chart.png"))

    results = {
        "own_elasticity_range": [round(own_min, 3), round(own_max, 3)],
        "mean_promo_lift_pct": round(mean_promo_lift_pct, 2),
        "display_log_lift_diff": round(disp_yes - disp_no, 3),
        "feature_log_lift_diff": round(feat_yes - feat_no, 3),
        "post_promo_dip_lag1_pct": round(dip1_pct, 2),
        "post_promo_dip_lag2_pct": round(dip2_pct, 2),
        "cannibalization_sister_pct": round(cannib_pct, 2),
        "promo_holiday_share": round(promo_holiday_rate, 3),
        "overall_holiday_share": round(all_holiday_rate, 3),
        "did_treated_vs_holdout_log_lift": round(did_lift, 3),
        "n_cannib_only_rows": int(len(cannib_only)),
        "chart_path": str(chart_path),
    }
    return results


def _plot_sample_sku(
    sales: pd.DataFrame,
    stores: pd.DataFrame,
    products: pd.DataFrame,
    decomp: pd.DataFrame,
    out_path: Path,
) -> Path:
    treated_stores = set(stores.loc[~stores["is_holdout"], "store"].tolist())
    t_sales = sales[sales["store"].isin(treated_stores)]

    # Pick a SKU at RET-A with a clear mix of promos, dips, and sister promos
    ret_id = sales["retailer"].iloc[0]
    counts = (
        t_sales[(t_sales["retailer"] == ret_id) & (t_sales["depth"] > 0)]
        .groupby("sku")["week"]
        .nunique()
        .sort_values(ascending=False)
    )
    sample_sku = str(counts.index[0])
    sku_name = str(products.loc[products["sku"] == sample_sku, "name"].iloc[0])
    sub_group = str(products.loc[products["sku"] == sample_sku, "substitute_group"].iloc[0])
    sisters = products[(products["substitute_group"] == sub_group) & (products["sku"] != sample_sku)]["sku"].tolist()
    sister_sku = sisters[0] if sisters else None

    df_sku = (
        t_sales[(t_sales["retailer"] == ret_id) & (t_sales["sku"] == sample_sku)]
        .groupby("week", as_index=False)
        .agg(units=("units", "sum"), depth=("depth", "max"))
        .sort_values("week")
    )

    # Show weeks 0–103 (2 years) for readability while still displaying clear peaks/dips
    sub_w = df_sku[df_sku["week"] < 104].copy()
    promo_wks = sub_w[sub_w["depth"] > 0]

    fig, axes = plt.subplots(2 if sister_sku else 1, 1, figsize=(12, 6.2), sharex=True)
    ax0 = axes[0] if sister_sku else axes

    ax0.plot(sub_w["week"], sub_w["units"], color="#1f2937", linewidth=1.3, label=f"{sample_sku} weekly units")
    ax0.scatter(
        promo_wks["week"],
        promo_wks["units"],
        color="#d9460f",
        s=36,
        zorder=5,
        label="Promo week",
    )
    # Mark post-promo week +1
    dip1_wks = sorted(set(w + 1 for w in promo_wks["week"].tolist() if w + 1 < 104 and w + 1 not in set(promo_wks["week"])))
    dip_pts = sub_w[sub_w["week"].isin(dip1_wks)]
    ax0.scatter(
        dip_pts["week"],
        dip_pts["units"],
        color="#2563eb",
        marker="v",
        s=26,
        zorder=4,
        label="Week +1 post-promo",
    )
    ax0.set_title(f"{sample_sku} ({sku_name}) at {ret_id} — Weeks 0–103 (synthetic data)")
    ax0.set_ylabel("Units (non-holdout stores)")
    ax0.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax0.legend(loc="upper right", frameon=False, fontsize=9)

    if sister_sku:
        df_sis = (
            t_sales[(t_sales["retailer"] == ret_id) & (t_sales["sku"] == sister_sku)]
            .groupby("week", as_index=False)
            .agg(units=("units", "sum"), depth=("depth", "max"))
            .sort_values("week")
        )
        sis_w = df_sis[df_sis["week"] < 104]
        ax1 = axes[1]
        ax1.plot(sis_w["week"], sis_w["units"], color="#374151", linewidth=1.2, label=f"Sister {sister_sku}")
        for w in promo_wks["week"].tolist():
            ax1.axvline(w, color="#d9460f", alpha=0.20, linewidth=1.5)
        ax1.set_title(f"Sister SKU {sister_sku} (same substitute group {sub_group}; vertical lines = {sample_sku} promos)")
        ax1.set_ylabel("Units")
        ax1.set_xlabel("Week")
        ax1.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax1.legend(loc="upper right", frameon=False, fontsize=9)
    else:
        ax0.set_xlabel("Week")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    res = run_checks()
    print(json.dumps(res, indent=2))
    print("ALL PLANTED-EFFECT CHECKS PASSED")


if __name__ == "__main__":
    main()
