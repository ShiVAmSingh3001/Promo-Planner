"""GenAI Eval 4: Groundedness check on planner summaries and retailer pitches.

Runs on the saved Phase 4 Y4-Q4 plans across all 3 retailers and verifies:
1. 100% of numbers trace to deterministic tool placeholders.
2. Retailer pitch strictly uses the allowlist schema and contains zero internal
   cost/margin/profit/ROI terms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.llm.client import LLMClient, get_llm_settings
from backend.llm.narrative import (
    PlannerEventFact,
    PlannerSummaryPayload,
    RetailerPitchEvent,
    RetailerPitchPayload,
    generate_planner_summary,
    generate_retailer_pitch,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="mock", choices=["mock", "gemini"])
    args = parser.parse_args()

    client = LLMClient(get_llm_settings(provider_override=args.provider))
    plans = json.loads(Path("data/generated/phase4_plans.json").read_text(encoding="utf-8"))

    summaries_ok = 0
    pitches_ok = 0
    leaks = 0
    results = {}

    for ret_id, pdict in sorted(plans.items()):
        cands = sorted(pdict["selected_candidates"], key=lambda c: -c["net_profit_mean"])
        top_ev = [
            PlannerEventFact(
                event_id=c["candidate_id"],
                retailer=ret_id,
                sku=c["sku"],
                week_in_quarter=c["week_in_quarter"],
                mechanic=c["mechanic"],
                depth=c["depth"],
                trade_spend_inr=c["trade_spend"],
                net_profit_inr=c["net_profit_mean"],
                roi=c["roi_mean"],
                forecast_units=c["promo_units_mean"],
                p10_units=c["intervals"]["units"]["p10"],
                p90_units=c["intervals"]["units"]["p90"],
            )
            for c in cands[:5]
        ]
        summary_payload = PlannerSummaryPayload(
            retailer=ret_id,
            quarter="Y4-Q4",
            n_events=len(cands),
            budget_inr=pdict["budget_inr"],
            total_trade_spend_inr=pdict["trade_spend_inr"],
            total_igp_inr=pdict["expected_igp_inr"],
            total_promo_cost_inr=pdict["expected_promo_cost_inr"],
            total_net_profit_inr=pdict["expected_net_profit_inr"],
            open_violations=len(pdict["open_violations"]),
            top_events=top_ev,
            cited_review_ids=[],
        )
        s_res = generate_planner_summary(summary_payload, llm_client=client)
        if s_res.grounded_100pct:
            summaries_ok += 1

        pitch_events = [
            RetailerPitchEvent(
                sku=c["sku"],
                week=c["week_in_quarter"],
                mechanic=c["mechanic"],
                depth=c["depth"],
                shelf_price=round(c["regular_price"] * (1.0 - c["depth"]), 2),
                forecast_units=c["promo_units_mean"],
                funding_per_unit=round(c["funding_share"] * c["depth"] * c["regular_price"], 2),
            )
            for c in cands[:5]
        ]
        pitch_res = generate_retailer_pitch(
            RetailerPitchPayload(retailer=ret_id, quarter="Y4-Q4", events=pitch_events),
            llm_client=client,
        )
        if pitch_res.grounded_100pct:
            pitches_ok += 1

        low = pitch_res.text.lower()
        for bad in ("cost", "margin", "wholesale", "net profit", "roi"):
            if bad in low:
                leaks += 1

        results[ret_id] = {
            "summary_grounded": s_res.grounded_100pct,
            "pitch_grounded": pitch_res.grounded_100pct,
            "summary_sample": s_res.text,
            "pitch_sample": pitch_res.text[:260],
        }

    n = len(plans)
    print(
        json.dumps(
            {
                "provider": args.provider,
                "n_retailers": n,
                "planner_summaries_grounded_rate": round(summaries_ok / max(n, 1), 4),
                "retailer_pitches_grounded_rate": round(pitches_ok / max(n, 1), 4),
                "internal_term_leaks_in_pitch": leaks,
                "details": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
