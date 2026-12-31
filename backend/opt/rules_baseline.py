"""Deterministic rules baseline (SPEC section 7).

Repeats last year's same-quarter events with positive estimated post-event ROI,
drops non-positive ones, and greedily applies all hard contract constraints
sorted by ROI descending.

Uses observable data only — never reads data/ground_truth/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel

from backend.core.config import AppConfig, load_config
from backend.core.constraints import PlannedEvent, Violation, check_plan
from backend.core.money import compute_event_economics_from_prices
from backend.core.schemas import ContractTerms
from backend.data.store import load_table


class RulesBaselineResult(BaseModel):
    source_year: int
    source_quarter: int
    n_last_year_events: int
    n_accepted: int
    n_rejected_neg_roi: int
    n_rejected_constraint: int
    share_accepted: float
    share_rejected_neg_roi: float
    share_rejected_constraint: float
    total_igp_inr: float
    total_promo_cost_inr: float
    total_net_profit_inr: float
    total_trade_spend_inr: float
    by_retailer: Dict[str, Dict[str, float]]
    accepted_events: List[PlannedEvent]
    rejected_neg_roi_ids: List[str]
    rejected_constraint_ids: List[str]
    violations: List[Violation]


def contracts_from_config(cfg: AppConfig, verified: bool = True) -> Dict[str, ContractTerms]:
    """Build ContractTerms dict from config.yaml (used for offline baseline runs)."""
    out: Dict[str, ContractTerms] = {}
    for ret in cfg.active_retailers():
        out[ret.id] = ContractTerms(
            retailer_id=ret.id,
            retailer_name=ret.name,
            effective_quarter="rules-baseline",
            quarterly_budget_inr=ret.quarterly_budget_inr,
            slot_limit_per_week=ret.slot_limit_per_week,
            margin_floor=ret.margin_floor,
            funding_share=ret.funding_share,
            allowed_depths=ret.allowed_depths,
            display_fee_inr=ret.display_fee_inr,
            feature_fee_inr=ret.feature_fee_inr,
            blackout_weeks_in_quarter=ret.blackout_weeks_in_quarter,
            max_events_per_sku_quarter=ret.max_events_per_sku_quarter,
            min_gap_weeks=ret.min_gap_weeks,
            verified=verified,
        )
    return out


def _observable_baseline_and_dip(
    sales_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    events_df: pd.DataFrame,
    max_obs_week: int,
) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str, int], float], set]:
    """Compute observable non-promo/non-dip baseline means over non-holdout stores."""
    treated_stores = set(stores_df.loc[~stores_df["is_holdout"], "store"].tolist())
    t_sales = sales_df[(sales_df["store"].isin(treated_stores)) & (sales_df["week"] <= max_obs_week)]
    sku_wk = (
        t_sales.groupby(["retailer", "sku", "week"], as_index=False)
        .agg(units=("units", "sum"), is_promo=("depth", lambda s: int((s > 0).any())))
    )
    promo_keys = set(
        zip(
            sku_wk.loc[sku_wk["is_promo"] == 1, "retailer"].tolist(),
            sku_wk.loc[sku_wk["is_promo"] == 1, "sku"].tolist(),
            sku_wk.loc[sku_wk["is_promo"] == 1, "week"].tolist(),
        )
    )
    # Mark post-promo dip weeks (+1, +2) so baseline is not pulled down by pantry loading
    dip_keys = set()
    for ret, sku, wk in promo_keys:
        dip_keys.add((ret, sku, wk + 1))
        dip_keys.add((ret, sku, wk + 2))

    sku_wk["is_clean"] = [
        (r, s, int(w)) not in promo_keys and (r, s, int(w)) not in dip_keys
        for r, s, w in zip(sku_wk["retailer"], sku_wk["sku"], sku_wk["week"])
    ]
    clean_avg = (
        sku_wk[sku_wk["is_clean"]]
        .groupby(["retailer", "sku"])["units"]
        .mean()
        .to_dict()
    )
    obs_lookup = sku_wk.set_index(["retailer", "sku", "week"])["units"].to_dict()
    return clean_avg, obs_lookup, promo_keys


def run_rules_baseline(
    config_path: str | Path = "config.yaml",
    source_year: Optional[int] = None,
    source_quarter: Optional[int] = None,
    contracts_by_retailer: Optional[Dict[str, ContractTerms]] = None,
) -> RulesBaselineResult:
    """Run the deterministic rules baseline on a prior quarter's events."""
    cfg = load_config(config_path)
    out_dir = Path(cfg.data.output_dir)

    products_df = load_table("products", out_dir)
    stores_df = load_table("stores", out_dir)
    sales_df = load_table("sales_weekly", out_dir)
    events_df = load_table("events_history", out_dir)

    if source_year is None or source_quarter is None:
        # Default to the latest complete quarter available (year 4 Q4 in 208-week dataset)
        max_yr = int(events_df["year_num"].max())
        yr_events = events_df[events_df["year_num"] == max_yr]
        source_year = max_yr
        source_quarter = int(yr_events["quarter_num"].max())

    sub_group_map = products_df.set_index("sku")["substitute_group"].to_dict()
    contracts = contracts_by_retailer or contracts_from_config(cfg, verified=True)

    q_events = events_df[
        (events_df["year_num"] == source_year) & (events_df["quarter_num"] == source_quarter)
    ].copy()
    max_obs_week = int(q_events["week"].max()) + 2 if not q_events.empty else int(sales_df["week"].max())
    max_obs_week = min(max_obs_week, int(sales_df["week"].max()))

    clean_avg, obs_lookup, promo_keys = _observable_baseline_and_dip(
        sales_df, stores_df, events_df, max_obs_week
    )

    scored: List[Tuple[float, PlannedEvent, float, float, float, float]] = []
    rejected_neg_roi_ids: List[str] = []

    for _, row in q_events.iterrows():
        ret = str(row["retailer"])
        sku = str(row["sku"])
        wk = int(row["week"])
        base = float(clean_avg.get((ret, sku), row["promo_units_total"] * 0.7))
        u = float(row["promo_units_total"])

        # Observable post-promo dip on non-promo follow-on weeks (+1, +2)
        dip_obs = 0.0
        for lag in (1, 2):
            key = (ret, sku, wk + lag)
            if key in obs_lookup and key not in promo_keys:
                dip_obs += max(0.0, base - float(obs_lookup[key]))

        econ = compute_event_economics_from_prices(
            regular_price=float(row["regular_price"]),
            wholesale_price=float(row["wholesale_price"]),
            unit_cost=float(row["unit_cost"]),
            depth=float(row["depth"]),
            funding_share=float(row["funding_share"]),
            baseline_units=base,
            promo_units=u,
            fees=float(row["fees_inr"]),
            dip_units=dip_obs,
            cannibalization_margin_lost=0.0,  # rules baseline has no cross-price model
        )

        ev = PlannedEvent(
            event_id=str(row["event_id"]),
            retailer=ret,
            sku=sku,
            substitute_group=str(sub_group_map[sku]),
            week_in_quarter=int(row["week_in_quarter"]),
            mechanic=str(row["mechanic"]),
            depth=float(row["depth"]),
            display=int(row["display"]),
            feature=int(row["feature"]),
            regular_price=float(row["regular_price"]),
            wholesale_price=float(row["wholesale_price"]),
            unit_cost=float(row["unit_cost"]),
            funding_share=float(row["funding_share"]),
            fees_inr=float(row["fees_inr"]),
            baseline_units=base,
            promo_units=u,
            dip_units=dip_obs,
            cannibalization_margin_lost=0.0,
        )

        if econ.roi is None or econ.roi <= 0.0:
            rejected_neg_roi_ids.append(ev.event_id)
        else:
            scored.append(
                (
                    econ.roi,
                    ev,
                    econ.incremental_gross_profit,
                    econ.promo_cost,
                    econ.net_profit,
                    econ.trade_spend,
                )
            )

    # Sort ROI-positive candidates descending and apply hard constraints greedily
    scored.sort(key=lambda t: (-t[0], t[1].event_id))
    accepted: List[PlannedEvent] = []
    rejected_constraint_ids: List[str] = []
    tot_igp = tot_cost = tot_net = tot_spend = 0.0
    by_ret: Dict[str, Dict[str, float]] = {}

    for ret in cfg.active_retailers():
        by_ret[ret.id] = {
            "accepted": 0.0,
            "net_profit_inr": 0.0,
            "trade_spend_inr": 0.0,
            "budget_inr": float(contracts[ret.id].quarterly_budget_inr),
        }

    for _, ev, igp, p_cost, net_p, spend in scored:
        trial = accepted + [ev]
        if not check_plan(trial, contracts, require_verified=True):
            accepted.append(ev)
            tot_igp += igp
            tot_cost += p_cost
            tot_net += net_p
            tot_spend += spend
            by_ret[ev.retailer]["accepted"] += 1.0
            by_ret[ev.retailer]["net_profit_inr"] += net_p
            by_ret[ev.retailer]["trade_spend_inr"] += spend
        else:
            rejected_constraint_ids.append(ev.event_id)

    n_total = len(q_events)
    n_acc = len(accepted)
    n_neg = len(rejected_neg_roi_ids)
    n_con = len(rejected_constraint_ids)
    denom = float(n_total) if n_total > 0 else 1.0

    for ret_id in by_ret:
        by_ret[ret_id]["net_profit_inr"] = round(by_ret[ret_id]["net_profit_inr"], 2)
        by_ret[ret_id]["trade_spend_inr"] = round(by_ret[ret_id]["trade_spend_inr"], 2)

    final_viols = check_plan(accepted, contracts, require_verified=True)

    return RulesBaselineResult(
        source_year=source_year,
        source_quarter=source_quarter,
        n_last_year_events=n_total,
        n_accepted=n_acc,
        n_rejected_neg_roi=n_neg,
        n_rejected_constraint=n_con,
        share_accepted=round(n_acc / denom, 4),
        share_rejected_neg_roi=round(n_neg / denom, 4),
        share_rejected_constraint=round(n_con / denom, 4),
        total_igp_inr=round(tot_igp, 2),
        total_promo_cost_inr=round(tot_cost, 2),
        total_net_profit_inr=round(tot_net, 2),
        total_trade_spend_inr=round(tot_spend, 2),
        by_retailer=by_ret,
        accepted_events=accepted,
        rejected_neg_roi_ids=rejected_neg_roi_ids,
        rejected_constraint_ids=rejected_constraint_ids,
        violations=final_viols,
    )


def main() -> None:
    res = run_rules_baseline()
    summary = res.model_dump(exclude={"accepted_events", "rejected_neg_roi_ids", "rejected_constraint_ids"})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
