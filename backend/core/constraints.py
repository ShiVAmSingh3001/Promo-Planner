"""Independent deterministic constraint checker for trade promotion plans.

Hard rules:
- No LLM ever decides whether a plan passes or fails.
- This module must NEVER import the optimizer (backend.opt).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from backend.core.money import retailer_promo_margin
from backend.core.schemas import ContractTerms


class PlannedEvent(BaseModel):
    event_id: str
    retailer: str
    sku: str
    substitute_group: str
    week_in_quarter: int = Field(ge=1, le=13)
    mechanic: str = "price_off"
    depth: float = Field(gt=0.0, lt=1.0)
    display: int = Field(ge=0, le=1, default=0)
    feature: int = Field(ge=0, le=1, default=0)
    regular_price: float = Field(gt=0.0)
    wholesale_price: float = Field(gt=0.0)
    unit_cost: float = Field(gt=0.0)
    funding_share: float = Field(gt=0.0, le=1.0)
    fees_inr: float = Field(ge=0.0, default=0.0)
    baseline_units: float = Field(ge=0.0)
    promo_units: float = Field(ge=0.0)
    dip_units: float = Field(ge=0.0, default=0.0)
    cannibalization_margin_lost: float = Field(ge=0.0, default=0.0)

    def trade_spend(self) -> float:
        funding_per_unit = self.funding_share * self.depth * self.regular_price
        return self.promo_units * funding_per_unit + self.fees_inr


class Violation(BaseModel):
    rule_id: str
    retailer: str
    event_ids: List[str]
    message: str


def check_plan(
    events: List[PlannedEvent],
    contracts_by_retailer: Dict[str, ContractTerms],
    require_verified: bool = True,
    depth_tol: float = 1e-6,
) -> List[Violation]:
    """Validate a quarterly plan against deterministic contract rules.

    Returns an empty list when all rules pass.
    """
    violations: List[Violation] = []
    if not events:
        return violations

    by_retailer: Dict[str, List[PlannedEvent]] = defaultdict(list)
    for ev in events:
        by_retailer[ev.retailer].append(ev)

    for ret_id, ret_events in sorted(by_retailer.items()):
        contract: Optional[ContractTerms] = contracts_by_retailer.get(ret_id)
        if contract is None:
            violations.append(
                Violation(
                    rule_id="MISSING_CONTRACT",
                    retailer=ret_id,
                    event_ids=[e.event_id for e in ret_events],
                    message=f"No contract terms available for retailer {ret_id}.",
                )
            )
            continue

        if require_verified and not contract.verified:
            violations.append(
                Violation(
                    rule_id="UNVERIFIED_CONTRACT",
                    retailer=ret_id,
                    event_ids=[e.event_id for e in ret_events],
                    message=f"Contract terms for {ret_id} have not been human-verified.",
                )
            )

        # 1. Quarterly trade-spend budget
        total_spend = sum(e.trade_spend() for e in ret_events)
        if total_spend > contract.quarterly_budget_inr + 1e-6:
            violations.append(
                Violation(
                    rule_id="BUDGET_EXCEEDED",
                    retailer=ret_id,
                    event_ids=[e.event_id for e in ret_events],
                    message=(
                        f"Total trade spend Rs. {total_spend:,.2f} exceeds "
                        f"budget Rs. {contract.quarterly_budget_inr:,.2f}."
                    ),
                )
            )

        # Per-event rules: allowed depth band, margin floor, blackout weeks
        for ev in ret_events:
            if not any(abs(ev.depth - d) <= depth_tol for d in contract.allowed_depths):
                violations.append(
                    Violation(
                        rule_id="DEPTH_BAND_INVALID",
                        retailer=ret_id,
                        event_ids=[ev.event_id],
                        message=(
                            f"{ev.sku} week {ev.week_in_quarter}: depth {ev.depth:.0%} "
                            f"not in allowed bands {[round(d, 4) for d in contract.allowed_depths]}."
                        ),
                    )
                )

            ret_margin = retailer_promo_margin(
                regular_price=ev.regular_price,
                wholesale_price=ev.wholesale_price,
                depth=ev.depth,
                funding_share=ev.funding_share,
            )
            if ret_margin < contract.margin_floor - 1e-9:
                violations.append(
                    Violation(
                        rule_id="MARGIN_FLOOR_VIOLATION",
                        retailer=ret_id,
                        event_ids=[ev.event_id],
                        message=(
                            f"{ev.sku} week {ev.week_in_quarter}: retailer margin "
                            f"{ret_margin:.2%} below floor {contract.margin_floor:.2%}."
                        ),
                    )
                )

            if ev.week_in_quarter in contract.blackout_weeks_in_quarter:
                violations.append(
                    Violation(
                        rule_id="BLACKOUT_WEEK_VIOLATION",
                        retailer=ret_id,
                        event_ids=[ev.event_id],
                        message=(
                            f"{ev.sku} scheduled in blackout week {ev.week_in_quarter}."
                        ),
                    )
                )

        # Per-week rules: slot limit, duplicate sku-week, substitute overlap
        by_week: Dict[int, List[PlannedEvent]] = defaultdict(list)
        for ev in ret_events:
            by_week[ev.week_in_quarter].append(ev)

        for wk, wk_events in sorted(by_week.items()):
            if len(wk_events) > contract.slot_limit_per_week:
                violations.append(
                    Violation(
                        rule_id="SLOT_LIMIT_EXCEEDED",
                        retailer=ret_id,
                        event_ids=[e.event_id for e in wk_events],
                        message=(
                            f"Week {wk}: {len(wk_events)} events exceed slot limit "
                            f"{contract.slot_limit_per_week}."
                        ),
                    )
                )

            by_sku_wk: Dict[str, List[PlannedEvent]] = defaultdict(list)
            by_sub_wk: Dict[str, List[PlannedEvent]] = defaultdict(list)
            for ev in wk_events:
                by_sku_wk[ev.sku].append(ev)
                by_sub_wk[ev.substitute_group].append(ev)

            for sku, dupes in sorted(by_sku_wk.items()):
                if len(dupes) > 1:
                    violations.append(
                        Violation(
                            rule_id="DUPLICATE_SKU_WEEK",
                            retailer=ret_id,
                            event_ids=[e.event_id for e in dupes],
                            message=f"{sku} has {len(dupes)} overlapping events in week {wk}.",
                        )
                    )

            for sub_grp, grp_events in sorted(by_sub_wk.items()):
                distinct_skus = {e.sku for e in grp_events}
                if len(distinct_skus) > 1:
                    violations.append(
                        Violation(
                            rule_id="SUBSTITUTE_OVERLAP",
                            retailer=ret_id,
                            event_ids=[e.event_id for e in grp_events],
                            message=(
                                f"Week {wk}: substitute group {sub_grp} has overlapping "
                                f"promos on {sorted(distinct_skus)}."
                            ),
                        )
                    )

        # Per-SKU rules: max events per quarter, minimum gap in weeks
        by_sku: Dict[str, List[PlannedEvent]] = defaultdict(list)
        for ev in ret_events:
            by_sku[ev.sku].append(ev)

        for sku, sku_events in sorted(by_sku.items()):
            ordered = sorted(sku_events, key=lambda e: (e.week_in_quarter, e.event_id))
            if len(ordered) > contract.max_events_per_sku_quarter:
                violations.append(
                    Violation(
                        rule_id="MAX_EVENTS_PER_SKU",
                        retailer=ret_id,
                        event_ids=[e.event_id for e in ordered],
                        message=(
                            f"{sku} has {len(ordered)} events, exceeding max "
                            f"{contract.max_events_per_sku_quarter}."
                        ),
                    )
                )

            for prev_ev, curr_ev in zip(ordered, ordered[1:]):
                gap = curr_ev.week_in_quarter - prev_ev.week_in_quarter
                if 0 < gap < contract.min_gap_weeks:
                    violations.append(
                        Violation(
                            rule_id="MIN_GAP_VIOLATION",
                            retailer=ret_id,
                            event_ids=[prev_ev.event_id, curr_ev.event_id],
                            message=(
                                f"{sku} events in weeks {prev_ev.week_in_quarter} and "
                                f"{curr_ev.week_in_quarter} have gap {gap} < {contract.min_gap_weeks}."
                            ),
                        )
                    )

    return violations
