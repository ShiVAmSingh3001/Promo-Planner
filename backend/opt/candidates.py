"""Candidate promotion generator and model scorer (SPEC section 9).

Generates SKU x week (13) x allowed depth x support (none, display, feature)
per retailer, pre-filters blackout weeks, depth bands and margin floors, and
scores every candidate using the trained Phase 3 baseline + uplift models,
explicitly including post-promo dip and cross-SKU cannibalization.

Never reads data/ground_truth/.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel

from backend.core.config import AppConfig
from backend.core.constraints import PlannedEvent
from backend.core.money import compute_event_economics_from_prices, retailer_promo_margin
from backend.core.schemas import ContractTerms
from backend.ml.baseline import (
    aggregate_retailer_sku_week,
    build_baseline_features,
    build_category_maps,
    fit_baseline_model,
)
from backend.ml.intervals import EventForecastIntervals, sample_event_intervals
from backend.ml.uplift import (
    UpliftModel,
    build_uplift_dataset,
    fit_hierarchical_uplift,
)


SUPPORT_OPTIONS: List[Tuple[str, int, int]] = [
    ("none", 0, 0),
    ("display", 1, 0),
    ("feature", 0, 1),
]


class ScoredCandidate(BaseModel):
    candidate_id: str
    retailer: str
    sku: str
    name: str
    category: str
    substitute_group: str
    week: int
    week_in_quarter: int
    mechanic: str
    depth: float
    display: int
    feature: int
    support_label: str
    regular_price: float
    wholesale_price: float
    unit_cost: float
    funding_share: float
    fees_inr: float
    baseline_units: float
    promo_units_mean: float
    dip_units: float
    cannibalization_margin_lost: float
    igp_mean: float
    promo_cost_mean: float
    net_profit_mean: float
    net_profit_std: float
    risk_adjusted_score: float
    trade_spend: float
    roi_mean: Optional[float]
    own_elasticity_std: float
    intervals: EventForecastIntervals

    def to_planned_event(self) -> PlannedEvent:
        return PlannedEvent(
            event_id=self.candidate_id,
            retailer=self.retailer,
            sku=self.sku,
            substitute_group=self.substitute_group,
            week_in_quarter=self.week_in_quarter,
            mechanic=self.mechanic,
            depth=self.depth,
            display=self.display,
            feature=self.feature,
            regular_price=self.regular_price,
            wholesale_price=self.wholesale_price,
            unit_cost=self.unit_cost,
            funding_share=self.funding_share,
            fees_inr=self.fees_inr,
            baseline_units=self.baseline_units,
            promo_units=self.promo_units_mean,
            dip_units=self.dip_units,
            cannibalization_margin_lost=self.cannibalization_margin_lost,
        )


def fit_models_for_quarter(
    sales_df: pd.DataFrame,
    products_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    origin_week: int,
    horizon_weeks: int = 13,
    seed: int = 42,
) -> Tuple[pd.DataFrame, UpliftModel]:
    """Fit baseline (LightGBM) and uplift (EB hierarchical) strictly on week < origin_week.

    Returns:
        (target_baseline_ret_sku_wk, fitted_uplift_model)
    """
    cat_maps = build_category_maps(products_df, stores_df, holidays_df)

    # Expanding OOF baseline predictions on [52, origin_week) for training uplift
    oof_parts: List[pd.DataFrame] = []
    for o_blk in range(52, origin_week, 13):
        blk_end = min(o_blk + 13, origin_week)
        feat_blk = build_baseline_features(sales_df, products_df, holidays_df, forecast_origin_week=o_blk)
        mdl_blk = fit_baseline_model(feat_blk, cat_maps, train_end_week_exclusive=o_blk, seed=seed, n_estimators=160)
        blk = feat_blk[(feat_blk["week"] >= o_blk) & (feat_blk["week"] < blk_end)].copy()
        if blk.empty:
            continue
        out = blk[["week", "retailer", "store", "sku"]].copy()
        out["baseline_pred"] = mdl_blk.predict(blk)
        oof_parts.append(out)

    oof_store = pd.concat(oof_parts, ignore_index=True)
    oof_ret_sku = aggregate_retailer_sku_week(oof_store, stores_df, include_holdout=False)

    # Fit uplift strictly before origin_week
    uplift_df, comp_ref = build_uplift_dataset(
        sales_df=sales_df,
        stores_df=stores_df,
        products_df=products_df,
        baseline_ret_sku_wk=oof_ret_sku,
        max_week_exclusive=origin_week,
        comp_ref_price=None,
    )
    uplift_model = fit_hierarchical_uplift(uplift_df, products_df, comp_ref)

    # Fit final baseline on all clean weeks < origin_week and predict [origin_week, origin_week + horizon)
    feat_target = build_baseline_features(sales_df, products_df, holidays_df, forecast_origin_week=origin_week)
    mdl_target = fit_baseline_model(
        feat_target, cat_maps, train_end_week_exclusive=origin_week, seed=seed, n_estimators=200
    )
    target_rows = feat_target[
        (feat_target["week"] >= origin_week) & (feat_target["week"] < origin_week + horizon_weeks)
    ].copy()
    target_out = target_rows[["week", "retailer", "store", "sku"]].copy()
    target_out["baseline_pred"] = mdl_target.predict(target_rows)
    target_ret_sku = aggregate_retailer_sku_week(target_out, stores_df, include_holdout=False)

    return target_ret_sku, uplift_model


def infer_competitor_promo_weeks_from_last_year(
    sales_df: pd.DataFrame,
    origin_week: int,
    horizon_weeks: int = 13,
    retailer_id: Optional[str] = None,
    sku_share_threshold: float = 0.15,
) -> Tuple[List[int], str]:
    """Infer competitor promo weeks from last year's same quarter (week - 52).

    Future competitor promos are unknown at planning time; this explicitly
    documents the assumption shown to the planner.
    """
    src_start = origin_week - 52
    src_end = src_start + horizon_weeks
    sub = sales_df[(sales_df["week"] >= src_start) & (sales_df["week"] < src_end)].copy()
    if retailer_id is not None:
        sub = sub[sub["retailer"] == retailer_id]
    if sub.empty:
        return [], "No prior-year competitor price history available; no competitor weeks avoided."

    # Reference regular competitor price from history strictly before origin_week
    hist = sales_df[sales_df["week"] < origin_week]
    if retailer_id is not None:
        hist = hist[hist["retailer"] == retailer_id]
    ref_comp = hist.groupby("sku")["competitor_price"].quantile(0.95).to_dict()

    sub["ref_comp"] = sub["sku"].map(ref_comp).fillna(sub["competitor_price"])
    sub["is_comp_promo"] = (sub["competitor_price"] < sub["ref_comp"] * 0.98).astype(int)
    wk_share = sub.groupby("week")["is_comp_promo"].mean().to_dict()

    avoid_wks: List[int] = []
    for wk_in_q in range(1, horizon_weeks + 1):
        src_w = src_start + wk_in_q - 1
        if float(wk_share.get(src_w, 0.0)) >= sku_share_threshold:
            avoid_wks.append(wk_in_q)

    msg = (
        f"Future competitor promos are unknown; assumed last year's same-quarter "
        f"competitor promo weeks (threshold {int(sku_share_threshold * 100)}% of SKUs discounted): "
        f"{avoid_wks if avoid_wks else 'none'}."
    )
    return avoid_wks, msg


def build_scored_candidates(
    retailer_id: str,
    contract: ContractTerms,
    products_df: pd.DataFrame,
    target_baseline: pd.DataFrame,
    uplift_model: UpliftModel,
    origin_week: int,
    risk_aversion_lambda: float = 0.5,
    mechanic: str = "price_off",
    weeks_to_avoid: Optional[List[int]] = None,
    depth_cap: Optional[float] = None,
    excluded_skus: Optional[List[str]] = None,
    priority_skus: Optional[List[str]] = None,
    priority_bonus_inr: float = 0.0,
    n_mc_draws: int = 100,
    seed: int = 42,
) -> Tuple[List[ScoredCandidate], Dict[str, int]]:
    """Build and score feasible candidates for one retailer."""
    avoid_set = set(contract.blackout_weeks_in_quarter) | set(weeks_to_avoid or [])
    excl_set = set(excluded_skus or [])
    prio_set = set(priority_skus or [])

    base_map: Dict[Tuple[str, str, int], float] = target_baseline.set_index(
        ["retailer", "sku", "week"]
    )["baseline_units"].to_dict()

    sub_groups: Dict[str, List[str]] = {}
    prod_info: Dict[str, Dict[str, object]] = {}
    for _, row in products_df.iterrows():
        sku = str(row["sku"])
        sg = str(row["substitute_group"])
        sub_groups.setdefault(sg, []).append(sku)
        prod_info[sku] = {
            "name": str(row["name"]),
            "category": str(row["category"]),
            "substitute_group": sg,
            "regular_price": float(row["regular_price"]),
            "wholesale_price": float(row["wholesale_price"]),
            "unit_cost": float(row["unit_cost"]),
        }

    # Pre-filter allowed depths
    allowed_depths = [
        float(d) for d in contract.allowed_depths
        if depth_cap is None or d <= depth_cap + 1e-9
    ]

    filter_counts = {
        "total_grid": 0,
        "filtered_blackout": 0,
        "filtered_excluded_sku": 0,
        "filtered_margin_floor": 0,
        "scored": 0,
    }

    candidates: List[ScoredCandidate] = []
    # Index 1 is log_price_ratio inside uplift FEATURE_NAMES
    for sku in sorted(prod_info.keys()):
        p = prod_info[sku]
        if sku in excl_set:
            filter_counts["filtered_excluded_sku"] += 13 * len(allowed_depths) * len(SUPPORT_OPTIONS)
            continue
        reg_p = float(p["regular_price"])
        ws_p = float(p["wholesale_price"])
        cost_p = float(p["unit_cost"])
        sg = str(p["substitute_group"])
        sisters = [s for s in sub_groups[sg] if s != sku]

        post = uplift_model.get_posterior(retailer_id, sku)
        own_elast_std = float(math.sqrt(max(0.0, post.cov[1, 1])))

        for wk_in_q in range(1, 14):
            wk = origin_week + wk_in_q - 1
            if wk_in_q in avoid_set:
                filter_counts["filtered_blackout"] += len(allowed_depths) * len(SUPPORT_OPTIONS)
                continue

            b_units = float(base_map.get((retailer_id, sku, wk), 0.0))
            if b_units <= 0.0:
                continue
            b_plus1 = float(base_map.get((retailer_id, sku, wk + 1), b_units))
            b_plus2 = float(base_map.get((retailer_id, sku, wk + 2), b_units))

            for depth in allowed_depths:
                filter_counts["total_grid"] += len(SUPPORT_OPTIONS)
                ret_margin = retailer_promo_margin(reg_p, ws_p, depth, contract.funding_share)
                if ret_margin < contract.margin_floor - 1e-9:
                    filter_counts["filtered_margin_floor"] += len(SUPPORT_OPTIONS)
                    continue

                # Post-promo dip units (weeks +1 and +2) from uplift model
                dip1_frac, dip2_frac = uplift_model.predict_dip_fraction(retailer_id, sku, depth)
                dip_units = b_plus1 * dip1_frac + b_plus2 * dip2_frac

                # Explicit cross-SKU cannibalization margin lost on sister SKUs
                cannib_margin = 0.0
                for sis in sisters:
                    sis_partners = max(1, len(sub_groups[sg]) - 1)
                    sis_b = float(base_map.get((retailer_id, sis, wk), 0.0))
                    sis_loss_frac = uplift_model.predict_sister_cannib_fraction(
                        retailer_id, sis, depth, n_sister_partners=sis_partners
                    )
                    sis_margin = float(prod_info[sis]["wholesale_price"]) - float(prod_info[sis]["unit_cost"])
                    cannib_margin += max(0.0, sis_b * sis_loss_frac * sis_margin)

                for sup_label, disp, feat in SUPPORT_OPTIONS:
                    fees = disp * contract.display_fee_inr + feat * contract.feature_fee_inr
                    x_ev = uplift_model.build_event_feature_vector(
                        depth=depth,
                        display=disp,
                        feature=feat,
                        mechanic=mechanic,
                        sister_log_price_ratio=0.0,
                        lead1_discount_log=0.0,
                        lag1_discount_log=0.0,
                        lag2_discount_log=0.0,
                        comp_log_price_ratio=0.0,
                    )
                    seed_key = f"{retailer_id}|{sku}|{wk}|{depth:.3f}|{sup_label}".encode("utf-8")
                    cand_seed = seed + (int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "big") % 100000)
                    iv = sample_event_intervals(
                        uplift_model=uplift_model,
                        retailer=retailer_id,
                        sku=sku,
                        baseline_units=b_units,
                        x_event=x_ev,
                        regular_price=reg_p,
                        wholesale_price=ws_p,
                        unit_cost=cost_p,
                        depth=depth,
                        funding_share=contract.funding_share,
                        fees=fees,
                        dip_units_mean=dip_units,
                        cannib_margin_lost_mean=cannib_margin,
                        n_draws=n_mc_draws,
                        seed=abs(cand_seed),
                        include_obs_noise=True,
                    )
                    promo_u_mean = iv.units.mean
                    econ = compute_event_economics_from_prices(
                        regular_price=reg_p,
                        wholesale_price=ws_p,
                        unit_cost=cost_p,
                        depth=depth,
                        funding_share=contract.funding_share,
                        baseline_units=b_units,
                        promo_units=promo_u_mean,
                        fees=fees,
                        dip_units=dip_units,
                        cannibalization_margin_lost=cannib_margin,
                    )
                    # Soft priority bonus affects ONLY solver objective score — never predicted net_profit or constraints.
                    # Guard: only favour events that already have positive risk-adjusted score (mean - lambda*std > 0).
                    base_score = iv.net_profit.mean - risk_aversion_lambda * iv.net_profit.std
                    score = base_score
                    if sku in prio_set and priority_bonus_inr > 0.0 and base_score > 0.0:
                        score = base_score + priority_bonus_inr

                    cand_id = f"{retailer_id}-{sku}-W{wk_in_q:02d}-D{int(round(depth * 100))}-{sup_label[:3].upper()}"
                    candidates.append(
                        ScoredCandidate(
                            candidate_id=cand_id,
                            retailer=retailer_id,
                            sku=sku,
                            name=str(p["name"]),
                            category=str(p["category"]),
                            substitute_group=sg,
                            week=wk,
                            week_in_quarter=wk_in_q,
                            mechanic=mechanic,
                            depth=depth,
                            display=disp,
                            feature=feat,
                            support_label=sup_label,
                            regular_price=reg_p,
                            wholesale_price=ws_p,
                            unit_cost=cost_p,
                            funding_share=contract.funding_share,
                            fees_inr=fees,
                            baseline_units=round(b_units, 2),
                            promo_units_mean=round(promo_u_mean, 2),
                            dip_units=round(dip_units, 2),
                            cannibalization_margin_lost=round(cannib_margin, 2),
                            igp_mean=round(econ.incremental_gross_profit, 2),
                            promo_cost_mean=round(econ.promo_cost, 2),
                            net_profit_mean=round(econ.net_profit, 2),
                            net_profit_std=round(iv.net_profit.std, 2),
                            risk_adjusted_score=round(score, 2),
                            trade_spend=round(econ.trade_spend, 2),
                            roi_mean=round(econ.roi, 4) if econ.roi is not None else None,
                            own_elasticity_std=round(own_elast_std, 4),
                            intervals=iv,
                        )
                    )
                    filter_counts["scored"] += 1

    return candidates, filter_counts
