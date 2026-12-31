"""Synthetic CPG trade promotion data generator.

Produces:
- Observable tables in data/generated/ (CSV + SQLite)
- True planted parameters & decompositions strictly in data/ground_truth/
- Retailer contract PDFs in data/contracts/ (plus truth JSON in ground_truth/)
- Post-event markdown review notes in data/reviews/
"""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.core.config import AppConfig, CategoryConfig, RetailerConfig, load_config
from backend.data.documents import generate_contract_pdfs, generate_review_notes
from backend.data.store import save_tables_to_csv_and_sqlite


INDIAN_CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Pune",
    "Chennai", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow",
]

FLAVORS = [
    "Classic Salted", "Masala Magic", "Cream & Onion", "Tangy Tomato",
    "Peri Peri", "Pudina Twist", "Roasted Jeera", "Chilli Lime",
    "Black Pepper", "Honey Butter", "Smoked Paprika", "Garlic Herb",
]

# Approximate Indian festival dates for 2023–2027 (month, day) with true log-lift
HOLIDAY_CALENDAR: Dict[int, List[Tuple[str, Tuple[int, int], float]]] = {
    2023: [
        ("Republic Day", (1, 26), 0.06),
        ("Holi", (3, 8), 0.16),
        ("Eid al-Fitr", (4, 22), 0.15),
        ("Independence Day", (8, 15), 0.08),
        ("Raksha Bandhan", (8, 30), 0.12),
        ("Ganesh Chaturthi", (9, 19), 0.10),
        ("Dussehra", (10, 24), 0.18),
        ("Diwali", (11, 12), 0.36),
        ("Christmas/New Year", (12, 25), 0.20),
    ],
    2024: [
        ("Republic Day", (1, 26), 0.06),
        ("Holi", (3, 25), 0.16),
        ("Eid al-Fitr", (4, 10), 0.15),
        ("Independence Day", (8, 15), 0.08),
        ("Raksha Bandhan", (8, 19), 0.12),
        ("Ganesh Chaturthi", (9, 7), 0.10),
        ("Dussehra", (10, 12), 0.18),
        ("Diwali", (11, 1), 0.36),
        ("Christmas/New Year", (12, 25), 0.20),
    ],
    2025: [
        ("Republic Day", (1, 26), 0.06),
        ("Holi", (3, 14), 0.16),
        ("Eid al-Fitr", (3, 31), 0.15),
        ("Independence Day", (8, 15), 0.08),
        ("Raksha Bandhan", (8, 9), 0.12),
        ("Ganesh Chaturthi", (8, 27), 0.10),
        ("Dussehra", (10, 2), 0.18),
        ("Diwali", (10, 20), 0.36),
        ("Christmas/New Year", (12, 25), 0.20),
    ],
    2026: [
        ("Republic Day", (1, 26), 0.06),
        ("Holi", (3, 4), 0.16),
        ("Eid al-Fitr", (3, 20), 0.15),
        ("Independence Day", (8, 15), 0.08),
        ("Raksha Bandhan", (8, 28), 0.12),
        ("Ganesh Chaturthi", (9, 14), 0.10),
        ("Dussehra", (10, 20), 0.18),
        ("Diwali", (11, 8), 0.36),
        ("Christmas/New Year", (12, 25), 0.20),
    ],
    2027: [
        ("Republic Day", (1, 26), 0.06),
        ("Holi", (3, 22), 0.16),
        ("Eid al-Fitr", (3, 10), 0.15),
        ("Independence Day", (8, 15), 0.08),
        ("Raksha Bandhan", (8, 17), 0.12),
        ("Ganesh Chaturthi", (9, 4), 0.10),
        ("Dussehra", (10, 9), 0.18),
        ("Diwali", (10, 29), 0.36),
        ("Christmas/New Year", (12, 25), 0.20),
    ],
}


def _generate_products(
    cfg: AppConfig, rng: np.random.Generator
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate products table + ground-truth SKU parameters."""
    cats = cfg.categories
    n_skus = cfg.data.n_skus
    n_cats = len(cats)
    sku_rows: List[Dict[str, Any]] = []
    param_rows: List[Dict[str, Any]] = []

    # Distribute SKUs evenly across categories
    cat_assignments: List[CategoryConfig] = [cats[i % n_cats] for i in range(n_skus)]
    cat_counts: Dict[str, int] = {}

    for idx, cat in enumerate(cat_assignments):
        c_idx = cat_counts.get(cat.name, 0)
        cat_counts[cat.name] = c_idx + 1
        sku = f"SKU-{idx + 1:03d}"
        brand = cat.brands[c_idx % len(cat.brands)]
        pack = cat.packs[c_idx % len(cat.packs)]
        flavor = FLAVORS[(idx * 3 + c_idx) % len(FLAVORS)]
        name = f"{brand} {flavor} {cat.name.title()} {pack}"

        # Pair SKUs into substitute groups of 2 within the same category
        group_num = c_idx // 2 + 1
        sub_group = f"{cat.name[:4].upper()}-SG{group_num:02d}"

        reg_price = float(np.round(rng.uniform(*cat.price_range_inr)))
        retail_margin = float(rng.uniform(*cat.retail_margin_range))
        wholesale_price = round(reg_price * (1.0 - retail_margin), 2)
        mfg_margin = float(rng.uniform(*cat.mfg_margin_range))
        unit_cost = round(wholesale_price * (1.0 - mfg_margin), 2)

        sku_rows.append(
            {
                "sku": sku,
                "name": name,
                "category": cat.name,
                "brand": brand,
                "pack": pack,
                "regular_price": reg_price,
                "wholesale_price": wholesale_price,
                "unit_cost": unit_cost,
                "substitute_group": sub_group,
            }
        )

        base_units = float(rng.uniform(*cat.base_weekly_units_range))
        sku_own_elast_offset = float(rng.normal(0.0, cat.own_elasticity_std))
        sku_display = float(max(0.05, rng.normal(cfg.effects.display_log_lift_mean, 0.04)))
        sku_feature = float(max(0.04, rng.normal(cfg.effects.feature_log_lift_mean, 0.03)))
        sku_cross = float(max(0.05, rng.normal(cat.cross_elasticity_mean, 0.06)))
        sku_comp = float(max(0.05, rng.normal(cfg.effects.competitor_elasticity_mean, 0.06)))

        param_rows.append(
            {
                "sku": sku,
                "category": cat.name,
                "substitute_group": sub_group,
                "base_weekly_units_per_store": round(base_units, 3),
                "own_elasticity_base": round(cat.own_elasticity_mean + sku_own_elast_offset, 4),
                "display_log_lift": round(sku_display, 4),
                "feature_log_lift": round(sku_feature, 4),
                "cross_price_elasticity": round(sku_cross, 4),
                "competitor_elasticity": round(sku_comp, 4),
                "seasonality_amp": cat.seasonality_amp,
                "seasonality_phase_week": cat.seasonality_phase_week,
            }
        )

    products_df = pd.DataFrame(sku_rows)
    # Fix any singleton substitute group by merging into the previous group of the same category
    group_sizes = products_df.groupby("substitute_group")["sku"].transform("count")
    for idx in products_df.index[group_sizes == 1]:
        cat_name = products_df.at[idx, "category"]
        others = products_df[(products_df["category"] == cat_name) & (products_df.index != idx)]
        if not others.empty:
            target_group = others.iloc[-1]["substitute_group"]
            products_df.at[idx, "substitute_group"] = target_group
            param_rows[idx]["substitute_group"] = target_group

    sku_params_df = pd.DataFrame(param_rows)
    return products_df, sku_params_df


def _generate_stores(
    cfg: AppConfig, retailers: List[RetailerConfig], rng: np.random.Generator
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate stores table (with 10% holdout flag) and ground-truth store multipliers."""
    rows: List[Dict[str, Any]] = []
    mult_rows: List[Dict[str, Any]] = []
    n_stores = cfg.data.stores_per_retailer
    n_holdout = max(1, int(round(n_stores * cfg.data.holdout_store_fraction)))

    for r_idx, ret in enumerate(retailers):
        holdout_indices = set(
            rng.choice(np.arange(n_stores), size=n_holdout, replace=False).tolist()
        )
        for s_idx in range(n_stores):
            store_id = f"{ret.id}-S{s_idx + 1:02d}"
            city = INDIAN_CITIES[(r_idx * 3 + s_idx) % len(INDIAN_CITIES)]
            is_holdout = s_idx in holdout_indices
            store_mult = float(np.clip(rng.normal(1.0, 0.14), 0.72, 1.32))
            rows.append(
                {
                    "store": store_id,
                    "retailer": ret.id,
                    "city": city,
                    "format": ret.tier,
                    "is_holdout": is_holdout,
                }
            )
            mult_rows.append(
                {
                    "store": store_id,
                    "retailer": ret.id,
                    "store_multiplier": round(store_mult, 4),
                    "is_holdout": is_holdout,
                }
            )

    return pd.DataFrame(rows), pd.DataFrame(mult_rows)


def _generate_holidays(cfg: AppConfig) -> Tuple[pd.DataFrame, Dict[int, float]]:
    """Generate observable Indian holiday calendar + hidden true holiday log-lift map."""
    start = date.fromisoformat(cfg.data.start_date)
    all_holiday_dates: List[Tuple[date, str, float]] = []
    for yr in range(start.year, start.year + math.ceil(cfg.data.n_weeks / 52) + 2):
        entries = HOLIDAY_CALENDAR.get(yr, HOLIDAY_CALENDAR[2026])
        for h_name, (m, d), lift in entries:
            all_holiday_dates.append((date(yr, m, d), h_name, lift))
    all_holiday_dates.sort(key=lambda x: x[0])

    rows: List[Dict[str, Any]] = []
    true_lifts: Dict[int, float] = {}

    for wk in range(cfg.data.n_weeks):
        wk_start = start + timedelta(days=wk * 7)
        wk_end = wk_start + timedelta(days=6)

        matched_name = ""
        matched_lift = 0.0
        for h_date, h_name, h_lift in all_holiday_dates:
            if wk_start <= h_date <= wk_end:
                if h_lift > matched_lift:
                    matched_name = h_name
                    matched_lift = h_lift
        # Compute days until next holiday from week start
        future_days = [(h_date - wk_start).days for h_date, _, _ in all_holiday_dates if h_date >= wk_start]
        days_to_next = min(future_days) if future_days else 30

        rows.append(
            {
                "week": wk,
                "week_start": wk_start.isoformat(),
                "holiday_name": matched_name if matched_name else "none",
                "is_holiday": bool(matched_name),
                "days_to_next_holiday": int(days_to_next),
            }
        )
        true_lifts[wk] = matched_lift

    return pd.DataFrame(rows), true_lifts


def generate_all(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Run the full Phase 1 synthetic data generation pipeline."""
    cfg = load_config(config_path)
    return generate_from_config(cfg)


def generate_from_config(cfg: AppConfig) -> Dict[str, Any]:
    """Generate all observable datasets, ground truth, PDFs, and reviews from an AppConfig."""
    rng = np.random.default_rng(cfg.seed)
    retailers = cfg.active_retailers()
    n_weeks = cfg.data.n_weeks

    products_df, sku_params_df = _generate_products(cfg, rng)
    stores_df, store_mult_df = _generate_stores(cfg, retailers, rng)
    holidays_df, true_holiday_lifts = _generate_holidays(cfg)

    n_skus = len(products_df)
    n_ret = len(retailers)
    sku_list = products_df["sku"].tolist()
    sku_to_idx = {s: i for i, s in enumerate(sku_list)}

    # Build substitute partner index lists per SKU
    sub_group_map = products_df.groupby("substitute_group")["sku"].apply(list).to_dict()
    sister_indices: List[List[int]] = []
    for s, grp in zip(products_df["sku"], products_df["substitute_group"]):
        sister_indices.append([sku_to_idx[x] for x in sub_group_map[grp] if x != s])

    # Arrays for fast vectorized generation
    reg_price = products_df["regular_price"].to_numpy()
    wholesale_price = products_df["wholesale_price"].to_numpy()
    unit_cost = products_df["unit_cost"].to_numpy()
    base_units_sku = sku_params_df["base_weekly_units_per_store"].to_numpy()
    own_elast_base = sku_params_df["own_elasticity_base"].to_numpy()
    display_lift_sku = sku_params_df["display_log_lift"].to_numpy()
    feature_lift_sku = sku_params_df["feature_log_lift"].to_numpy()
    cross_elast_sku = sku_params_df["cross_price_elasticity"].to_numpy()
    comp_elast_sku = sku_params_df["competitor_elasticity"].to_numpy()
    seas_amp_sku = sku_params_df["seasonality_amp"].to_numpy()
    seas_phase_sku = sku_params_df["seasonality_phase_week"].to_numpy()

    week_arr = np.arange(n_weeks)
    holiday_lift_arr = np.array([true_holiday_lifts[w] for w in range(n_weeks)], dtype=float)
    week_starts = holidays_df["week_start"].tolist()

    # Seasonality + trend matrix: shape (n_weeks, n_skus)
    seas_matrix = np.zeros((n_weeks, n_skus), dtype=float)
    for j in range(n_skus):
        woy = (week_arr % 52).astype(float)
        seas_matrix[:, j] = (
            seas_amp_sku[j] * np.sin(2.0 * math.pi * (woy - seas_phase_sku[j] + 13.0) / 52.0)
            + (cfg.effects.trend_per_year / 52.0) * week_arr
        )

    # Demand factor driving confounding: standardized seasonal + holiday index
    demand_index = seas_matrix + holiday_lift_arr[:, None]
    demand_z = (demand_index - demand_index.mean()) / (demand_index.std() + 1e-9)

    mechanics = ["price_off", "bundle", "bogo_equiv"]
    mech_probs = [0.65, 0.20, 0.15]
    mech_lifts = cfg.effects.mechanic_log_lift

    # Outputs collected across retailers
    sales_frames: List[pd.DataFrame] = []
    decomp_rows: List[Dict[str, Any]] = []
    event_rows: List[Dict[str, Any]] = []
    event_gt_rows: List[Dict[str, Any]] = []
    shipment_rows: List[Dict[str, Any]] = []
    sku_ret_elast_rows: List[Dict[str, Any]] = []

    event_counter = 0

    for ret in retailers:
        ret_id = ret.id
        own_elast_ret = np.clip(own_elast_base + ret.elasticity_offset, -4.0, -0.8)
        for j in range(n_skus):
            sku_ret_elast_rows.append(
                {
                    "retailer": ret_id,
                    "sku": sku_list[j],
                    "true_own_elasticity": round(float(own_elast_ret[j]), 4),
                    "true_display_log_lift": round(float(display_lift_sku[j]), 4),
                    "true_feature_log_lift": round(float(feature_lift_sku[j]), 4),
                    "true_cross_price_elasticity": round(float(cross_elast_sku[j]), 4),
                    "true_competitor_elasticity": round(float(comp_elast_sku[j]), 4),
                }
            )

        # Retailer stores
        ret_stores = store_mult_df[store_mult_df["retailer"] == ret_id].reset_index(drop=True)
        store_ids = ret_stores["store"].tolist()
        store_mults = ret_stores["store_multiplier"].to_numpy()
        store_holdout = ret_stores["is_holdout"].to_numpy(dtype=bool)
        n_ret_stores = len(store_ids)
        non_holdout_mask = ~store_holdout
        n_non_holdout = int(non_holdout_mask.sum())
        sum_non_holdout_mult = float(store_mults[non_holdout_mask].sum())

        # Competitor price ratio (occasional competitor discounts): shape (n_weeks, n_skus)
        comp_promo = rng.random((n_weeks, n_skus)) < 0.08
        comp_depth = np.where(comp_promo, rng.choice([0.10, 0.15, 0.20], size=(n_weeks, n_skus)), 0.0)
        comp_price = np.round(reg_price[None, :] * 1.02 * (1.0 - comp_depth), 2)
        comp_price_ratio = (comp_price / (reg_price[None, :] * 1.02))

        # Generate promotional calendar per (week, sku) with confounding
        depth_mat = np.zeros((n_weeks, n_skus), dtype=float)
        display_mat = np.zeros((n_weeks, n_skus), dtype=np.int8)
        feature_mat = np.zeros((n_weeks, n_skus), dtype=np.int8)
        mech_mat = np.full((n_weeks, n_skus), "none", dtype=object)

        base_logit = math.log(cfg.effects.promo_base_prob / (1.0 - cfg.effects.promo_base_prob))
        last_promo_week = np.full(n_skus, -100, dtype=int)
        quarter_counts = np.zeros((math.ceil(n_weeks / 13), n_skus), dtype=int)

        for w in range(n_weeks):
            q_idx = w // 13
            week_in_q = (w % 13) + 1
            if week_in_q in ret.blackout_weeks_in_quarter:
                continue
            slots_used = 0
            sku_order = rng.permutation(n_skus)
            for j in sku_order:
                if slots_used >= ret.slot_limit_per_week + 1:
                    break
                if w - last_promo_week[j] < max(2, ret.min_gap_weeks - 1):
                    continue
                if quarter_counts[q_idx, j] >= ret.max_events_per_sku_quarter + 1:
                    continue
                # Confounding: promos more likely in higher seasonal/holiday demand weeks
                logit = base_logit + cfg.effects.confounding_strength * demand_z[w, j]
                prob = 1.0 / (1.0 + math.exp(-np.clip(logit, -6.0, 6.0)))
                if rng.random() < prob:
                    d = float(rng.choice(ret.allowed_depths))
                    mech = str(rng.choice(mechanics, p=mech_probs))
                    disp = int(rng.random() < 0.45)
                    feat = int(rng.random() < 0.35)
                    depth_mat[w, j] = d
                    mech_mat[w, j] = mech
                    display_mat[w, j] = disp
                    feature_mat[w, j] = feat
                    last_promo_week[j] = w
                    quarter_counts[q_idx, j] += 1
                    slots_used += 1

        # Compute price ratios for promo vs non-holdout
        price_mat = np.round(reg_price[None, :] * (1.0 - depth_mat), 2)
        log_price_ratio = np.log(np.maximum(price_mat, 0.01) / reg_price[None, :])

        # Own promo log-lift (price + display + feature + mechanic)
        mech_lift_mat = np.vectorize(lambda m: float(mech_lifts.get(m, 0.0)))(mech_mat)
        own_price_lift = own_elast_ret[None, :] * log_price_ratio  # positive during promo
        own_promo_log_lift = (
            own_price_lift
            + display_mat * display_lift_sku[None, :]
            + feature_mat * feature_lift_sku[None, :]
            + mech_lift_mat
        )

        # Post-promo dip in weeks +1 and +2 (pantry loading from prior price-driven lift)
        dip_lag1_mat = np.zeros((n_weeks, n_skus), dtype=float)
        dip_lag2_mat = np.zeros((n_weeks, n_skus), dtype=float)
        for w in range(n_weeks):
            if w >= 1:
                dip_lag1_mat[w, :] = -cfg.effects.post_promo_dip_lag1_ratio * own_price_lift[w - 1, :]
            if w >= 2:
                dip_lag2_mat[w, :] = -cfg.effects.post_promo_dip_lag2_ratio * own_price_lift[w - 2, :]
        dip_log_mat = dip_lag1_mat + dip_lag2_mat

        # Cannibalization: cross-price effect from sister SKUs in the same substitute group
        cannib_log_mat = np.zeros((n_weeks, n_skus), dtype=float)
        for j in range(n_skus):
            sisters = sister_indices[j]
            if sisters:
                sister_log_pr = log_price_ratio[:, sisters].mean(axis=1)
                # sister_log_pr <= 0 when sister is promoted; positive cross_elast pulls focal demand down
                cannib_log_mat[:, j] = cross_elast_sku[j] * sister_log_pr

        # Competitor price effect (applies to both treated and holdout stores)
        comp_log_mat = comp_elast_sku[None, :] * np.log(comp_price_ratio)

        # Baseline log-demand (per store before store_multiplier)
        log_base_mat = (
            np.log(base_units_sku)[None, :]
            + seas_matrix
            + holiday_lift_arr[:, None]
            + comp_log_mat
        )
        base_units_mat = np.exp(log_base_mat)

        # Expected treated log-demand vs holdout log-demand
        log_treated_mat = log_base_mat + own_promo_log_lift + dip_log_mat + cannib_log_mat

        # Generate store-level sales_weekly
        # Vectorized over (week, sku) for each store to keep memory modest and fast
        ret_pos_totals = np.zeros((n_weeks, n_skus), dtype=int)
        treated_pos_totals = np.zeros((n_weeks, n_skus), dtype=int)

        w_grid = np.repeat(np.arange(n_weeks), n_skus)
        j_grid = np.tile(np.arange(n_skus), n_weeks)
        wk_start_grid = np.repeat(np.array(week_starts, dtype=object), n_skus)
        sku_grid = np.tile(np.array(sku_list, dtype=object), n_weeks)
        reg_price_grid = np.tile(reg_price, n_weeks)
        comp_price_grid = comp_price.ravel()

        for s_idx in range(n_ret_stores):
            s_id = store_ids[s_idx]
            s_mult = math.log(store_mults[s_idx])
            is_h = bool(store_holdout[s_idx])
            noise = rng.normal(0.0, cfg.effects.demand_noise_sigma, size=(n_weeks, n_skus))
            if is_h:
                lam = np.exp(log_base_mat + s_mult + noise)
                s_units = rng.poisson(np.clip(lam, 0.05, 1e6)).astype(int)
                s_price = reg_price_grid
                s_depth = np.zeros(n_weeks * n_skus, dtype=float)
                s_disp = np.zeros(n_weeks * n_skus, dtype=np.int8)
                s_feat = np.zeros(n_weeks * n_skus, dtype=np.int8)
                s_mech = np.full(n_weeks * n_skus, "none", dtype=object)
            else:
                lam = np.exp(log_treated_mat + s_mult + noise)
                s_units = rng.poisson(np.clip(lam, 0.05, 1e6)).astype(int)
                s_price = price_mat.ravel()
                s_depth = depth_mat.ravel()
                s_disp = display_mat.ravel()
                s_feat = feature_mat.ravel()
                s_mech = mech_mat.ravel()
                treated_pos_totals += s_units

            ret_pos_totals += s_units
            sales_frames.append(
                pd.DataFrame(
                    {
                        "week": w_grid,
                        "week_start": wk_start_grid,
                        "retailer": ret_id,
                        "store": s_id,
                        "sku": sku_grid,
                        "units": s_units.ravel(),
                        "price": s_price,
                        "regular_price": reg_price_grid,
                        "mechanic": s_mech,
                        "depth": s_depth,
                        "display": s_disp,
                        "feature": s_feat,
                        "competitor_price": comp_price_grid,
                    }
                )
            )

        # Record true retailer-level decomposition (non-holdout stores) strictly for ground_truth
        true_base_total = base_units_mat * sum_non_holdout_mult
        true_treated_total = np.exp(log_treated_mat) * sum_non_holdout_mult
        true_with_dip_only = np.exp(log_base_mat + dip_log_mat) * sum_non_holdout_mult
        true_with_cannib_only = np.exp(log_base_mat + cannib_log_mat) * sum_non_holdout_mult

        for w in range(n_weeks):
            for j in range(n_skus):
                if depth_mat[w, j] > 0 or dip_log_mat[w, j] < -1e-6 or cannib_log_mat[w, j] < -1e-6:
                    decomp_rows.append(
                        {
                            "week": w,
                            "retailer": ret_id,
                            "sku": sku_list[j],
                            "is_promo": int(depth_mat[w, j] > 0),
                            "true_baseline_units": round(float(true_base_total[w, j]), 2),
                            "true_expected_units": round(float(true_treated_total[w, j]), 2),
                            "observed_units": int(treated_pos_totals[w, j]),
                            "true_dip_units_lost": round(
                                float(max(0.0, true_base_total[w, j] - true_with_dip_only[w, j])), 2
                            ),
                            "true_cannib_units_lost": round(
                                float(max(0.0, true_base_total[w, j] - true_with_cannib_only[w, j])), 2
                            ),
                        }
                    )

        # Build historical events & ground truth economics for each event
        for w in range(n_weeks):
            year_num = (w // 52) + 1
            quarter_num = ((w % 52) // 13) + 1
            week_in_q = (w % 13) + 1
            for j in range(n_skus):
                if depth_mat[w, j] <= 0:
                    continue
                event_counter += 1
                ev_id = f"EVT-{event_counter:05d}"
                disp = int(display_mat[w, j])
                feat = int(feature_mat[w, j])
                fees = disp * ret.display_fee_inr + feat * ret.feature_fee_inr

                # True post-promo dip caused by THIS event in weeks w+1 and w+2
                dip_units_ev = 0.0
                for lag, ratio in [(1, cfg.effects.post_promo_dip_lag1_ratio), (2, cfg.effects.post_promo_dip_lag2_ratio)]:
                    w_l = w + lag
                    if w_l < n_weeks:
                        dip_log_ev = -ratio * own_price_lift[w, j]
                        dip_units_ev += float(true_base_total[w_l, j] * (1.0 - math.exp(dip_log_ev)))

                # True cannibalization margin lost on sister SKUs in week w
                cannib_margin_ev = 0.0
                for sis_j in sister_indices[j]:
                    sis_n = max(1, len(sister_indices[sis_j]))
                    sis_cannib_log = cross_elast_sku[sis_j] * (log_price_ratio[w, j] / sis_n)
                    sis_lost_units = float(true_base_total[w, sis_j] * (1.0 - math.exp(sis_cannib_log)))
                    sis_margin = float(wholesale_price[sis_j] - unit_cost[sis_j])
                    cannib_margin_ev += max(0.0, sis_lost_units * sis_margin)

                event_rows.append(
                    {
                        "event_id": ev_id,
                        "week": w,
                        "week_start": week_starts[w],
                        "year_num": year_num,
                        "quarter_num": quarter_num,
                        "week_in_quarter": week_in_q,
                        "retailer": ret_id,
                        "sku": sku_list[j],
                        "category": products_df.at[j, "category"],
                        "mechanic": str(mech_mat[w, j]),
                        "depth": float(depth_mat[w, j]),
                        "display": disp,
                        "feature": feat,
                        "regular_price": float(reg_price[j]),
                        "wholesale_price": float(wholesale_price[j]),
                        "unit_cost": float(unit_cost[j]),
                        "funding_share": float(ret.funding_share),
                        "fees_inr": float(fees),
                        "promo_units_total": int(treated_pos_totals[w, j]),
                        "n_promoted_stores": n_non_holdout,
                    }
                )
                event_gt_rows.append(
                    {
                        "event_id": ev_id,
                        "week": w,
                        "retailer": ret_id,
                        "sku": sku_list[j],
                        "true_baseline_units": round(float(true_base_total[w, j]), 2),
                        "true_expected_units": round(float(true_treated_total[w, j]), 2),
                        "true_dip_units": round(dip_units_ev, 2),
                        "true_cannib_margin_inr": round(cannib_margin_ev, 2),
                        "true_own_elasticity": round(float(own_elast_ret[j]), 4),
                    }
                )

        # Shipments table: 1-week lead smoothed POS + warehouse noise
        for w in range(n_weeks):
            src_w = min(w + 1, n_weeks - 1)
            noise_s = rng.normal(0.0, cfg.effects.shipment_noise_sigma, size=n_skus)
            ship_units = np.maximum(0, np.round(ret_pos_totals[src_w, :] * np.exp(noise_s))).astype(int)
            for j in range(n_skus):
                shipment_rows.append(
                    {
                        "week": w,
                        "week_start": week_starts[w],
                        "retailer": ret_id,
                        "sku": sku_list[j],
                        "units": int(ship_units[j]),
                    }
                )

    sales_df = pd.concat(sales_frames, ignore_index=True)
    shipments_df = pd.DataFrame(shipment_rows)
    events_df = pd.DataFrame(event_rows)
    events_gt_df = pd.DataFrame(event_gt_rows)
    decomp_df = pd.DataFrame(decomp_rows)
    sku_ret_elast_df = pd.DataFrame(sku_ret_elast_rows)

    # Simulated planner forecast (observable table — realistic noisy heuristic, never rigged)
    planner_df = _simulate_planner_forecasts(events_df, sales_df, stores_df, cfg, rng)

    # Save observable tables
    observable_tables = {
        "products": products_df,
        "stores": stores_df,
        "holidays": holidays_df,
        "sales_weekly": sales_df,
        "shipments": shipments_df,
        "events_history": events_df,
        "planner_forecast": planner_df,
    }
    save_tables_to_csv_and_sqlite(observable_tables, cfg.data.output_dir, cfg.data.sqlite_path)

    # Save ground truth strictly in data/ground_truth/
    gt_dir = Path(cfg.data.ground_truth_dir)
    gt_dir.mkdir(parents=True, exist_ok=True)
    sku_params_df.to_csv(gt_dir / "sku_params.csv", index=False)
    sku_ret_elast_df.to_csv(gt_dir / "sku_retailer_elasticities.csv", index=False)
    store_mult_df.to_csv(gt_dir / "store_multipliers.csv", index=False)
    decomp_df.to_csv(gt_dir / "sales_decomposition.csv", index=False)
    events_gt_df.to_csv(gt_dir / "events_ground_truth.csv", index=False)
    (gt_dir / "effects.json").write_text(
        json.dumps(
            {
                "seed": cfg.seed,
                "effects": cfg.effects.model_dump(),
                "holiday_lifts_by_week": {str(k): v for k, v in true_holiday_lifts.items() if v > 0},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Generate contract PDFs and review markdown files
    contract_pdfs = generate_contract_pdfs(
        retailers=retailers,
        contracts_dir=cfg.data.contracts_dir,
        ground_truth_contracts_dir=gt_dir / "contracts",
    )
    review_docs = generate_review_notes(
        events_df=events_df,
        sales_df=sales_df,
        products_df=products_df,
        reviews_dir=cfg.data.reviews_dir,
        n_docs=cfg.data.n_review_docs,
        seed=cfg.seed,
    )

    return {
        "row_counts": {k: len(v) for k, v in observable_tables.items()},
        "ground_truth_counts": {
            "sku_params": len(sku_params_df),
            "sku_retailer_elasticities": len(sku_ret_elast_df),
            "events_ground_truth": len(events_gt_df),
            "sales_decomposition": len(decomp_df),
        },
        "n_contract_pdfs": len(contract_pdfs),
        "n_review_docs": len(review_docs),
    }


def _simulate_planner_forecasts(
    events_df: pd.DataFrame,
    sales_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    cfg: AppConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create simulated planner forecasts using prior observable promo history + human noise."""
    if events_df.empty:
        return pd.DataFrame(
            columns=[
                "event_id", "week", "retailer", "sku",
                "planner_units_forecast", "planner_lift_pct", "basis",
            ]
        )

    treated_stores = set(stores_df.loc[~stores_df["is_holdout"], "store"].tolist())
    treated_sales = sales_df[sales_df["store"].isin(treated_stores)]
    sku_wk = (
        treated_sales.groupby(["retailer", "sku", "week"], as_index=False)
        .agg(units=("units", "sum"), is_promo=("depth", lambda s: int((s > 0).any())))
    )
    sku_wk = sku_wk.sort_values(["retailer", "sku", "week"])
    # Expanding mean of prior non-promo weeks only (zero future peeking)
    non_promo_by_key: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for (ret, sku), grp in sku_wk[sku_wk["is_promo"] == 0].groupby(["retailer", "sku"]):
        wks = grp["week"].to_numpy()
        vals = grp["units"].to_numpy(dtype=float)
        non_promo_by_key[(ret, sku)] = (wks, np.cumsum(vals) / np.arange(1, len(vals) + 1))

    ev_lookup = (
        events_df.groupby(["retailer", "sku", "quarter_num", "year_num"])["promo_units_total"]
        .mean()
        .to_dict()
    )
    cat_avg_lift = 0.40

    rows: List[Dict[str, Any]] = []
    for _, ev in events_df.iterrows():
        ret = ev["retailer"]
        sku = ev["sku"]
        wk = int(ev["week"])
        q_num = int(ev["quarter_num"])
        yr = int(ev["year_num"])

        wks_arr, cmean_arr = non_promo_by_key.get((ret, sku), (np.array([]), np.array([])))
        pos = int(np.searchsorted(wks_arr, wk, side="left")) - 1
        if pos >= 0:
            base_est = float(cmean_arr[pos])
        else:
            # First-week fallback before any non-promo history exists
            base_est = float(ev["promo_units_total"]) / 1.35

        prior_yr_units = ev_lookup.get((ret, sku, q_num, yr - 1))
        noise = float(rng.normal(0.0, cfg.effects.planner_forecast_noise_sigma))

        if prior_yr_units is not None and prior_yr_units > 0:
            raw_lift = (prior_yr_units - base_est) / max(base_est, 1.0)
            est_lift = raw_lift + cfg.effects.planner_lift_bias + noise
            basis = "last_year_same_sku_quarter_plus_noise"
        else:
            depth_rule = 2.0 * float(ev["depth"]) + 0.10 * int(ev["display"]) + 0.08 * int(ev["feature"])
            est_lift = max(-0.05, 0.5 * depth_rule + 0.5 * cat_avg_lift + cfg.effects.planner_lift_bias + noise)
            basis = "rule_of_thumb_plus_noise"

        est_lift = float(max(-0.20, est_lift))
        est_units = max(1.0, base_est * (1.0 + est_lift))
        rows.append(
            {
                "event_id": ev["event_id"],
                "week": wk,
                "retailer": ret,
                "sku": sku,
                "planner_units_forecast": round(est_units, 1),
                "planner_lift_pct": round(est_lift * 100.0, 2),
                "basis": basis,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    summary = generate_all()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
