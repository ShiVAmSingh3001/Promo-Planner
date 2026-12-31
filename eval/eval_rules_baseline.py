"""Evaluate the Phase 2 rules baseline against last year using ground truth.

Lives in eval/ (never in tests/) per AGENTS.md Rule 7.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from backend.core.config import load_config
from backend.core.money import compute_event_economics_from_prices
from backend.data.store import load_table
from backend.opt.rules_baseline import run_rules_baseline


def _true_event_profit(events_df: pd.DataFrame, events_gt_df: pd.DataFrame, event_ids: set[str]) -> dict:
    sub = events_df[events_df["event_id"].isin(event_ids)].merge(
        events_gt_df, on=["event_id", "week", "retailer", "sku"]
    )
    tot_igp = tot_cost = tot_net = tot_spend = 0.0
    n_neg_true = 0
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
        if econ.net_profit <= 0:
            n_neg_true += 1
    return {
        "n_events": len(sub),
        "n_unprofitable_true": n_neg_true,
        "true_igp_inr": round(tot_igp, 2),
        "true_promo_cost_inr": round(tot_cost, 2),
        "true_net_profit_inr": round(tot_net, 2),
        "trade_spend_inr": round(tot_spend, 2),
    }


def main() -> None:
    cfg = load_config("config.yaml")
    out_dir = Path(cfg.data.output_dir)
    gt_dir = Path(cfg.data.ground_truth_dir)

    res = run_rules_baseline("config.yaml")
    events_df = load_table("events_history", out_dir)
    events_gt_df = pd.read_csv(gt_dir / "events_ground_truth.csv")

    q_events = events_df[
        (events_df["year_num"] == res.source_year) & (events_df["quarter_num"] == res.source_quarter)
    ]
    all_ids = set(q_events["event_id"].tolist())
    acc_ids = {e.event_id for e in res.accepted_events}

    report = {
        "quarter": f"Y{res.source_year}-Q{res.source_quarter}",
        "rules_shares": {
            "n_last_year_events": res.n_last_year_events,
            "n_accepted": res.n_accepted,
            "n_rejected_neg_roi": res.n_rejected_neg_roi,
            "n_rejected_constraint": res.n_rejected_constraint,
            "share_accepted": res.share_accepted,
            "share_rejected_neg_roi": res.share_rejected_neg_roi,
            "share_rejected_constraint": res.share_rejected_constraint,
        },
        "rules_estimated_totals_inr": {
            "igp": res.total_igp_inr,
            "promo_cost": res.total_promo_cost_inr,
            "net_profit": res.total_net_profit_inr,
            "trade_spend": res.total_trade_spend_inr,
        },
        "ground_truth_last_year_all": _true_event_profit(events_df, events_gt_df, all_ids),
        "ground_truth_rules_accepted": _true_event_profit(events_df, events_gt_df, acc_ids),
        "open_violations": len(res.violations),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
