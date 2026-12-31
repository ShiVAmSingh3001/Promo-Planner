"""Deterministic decision maths for trade promotion economics.

All financial numbers used in plans come from this module — never from an LLM.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel


class EventEconomics(BaseModel):
    unit_margin: float
    funding_per_unit: float
    incremental_volume: float
    incremental_gross_profit: float
    promo_cost: float
    net_profit: float
    roi: Optional[float]
    trade_spend: float


def retailer_promo_margin(
    regular_price: float,
    wholesale_price: float,
    depth: float,
    funding_share: float,
) -> float:
    """Retailer gross margin fraction during a promotion.

    Formula (SPEC section 6 assumption):
        (P * (1 - d) - W + f) / (P * (1 - d)), where f = s * d * P
    """
    if regular_price <= 0:
        raise ValueError("regular_price must be positive")
    if not (0.0 <= depth < 1.0):
        raise ValueError("depth must be in [0, 1)")
    promo_shelf_price = regular_price * (1.0 - depth)
    funding_per_unit = funding_share * depth * regular_price
    return (promo_shelf_price - wholesale_price + funding_per_unit) / promo_shelf_price


def compute_event_economics(
    unit_margin: float,
    funding_per_unit: float,
    baseline_units: float,
    promo_units: float,
    fees: float,
    dip_units: float = 0.0,
    cannibalization_margin_lost: float = 0.0,
) -> EventEconomics:
    """Compute event economics from unit margin and per-unit funding (SPEC section 5).

    trade_spend = u * f + fees is the cash/credit paid to the retailer (used for budget).
    promo_cost = b * f + fees + dip * m is the economic cost denominator for ROI.
    ROI is None when promo_cost <= 0.
    """
    inc_vol = promo_units - baseline_units
    igp = inc_vol * (unit_margin - funding_per_unit) - cannibalization_margin_lost
    promo_cost = baseline_units * funding_per_unit + fees + dip_units * unit_margin
    net_profit = igp - promo_cost
    roi = (net_profit / promo_cost) if promo_cost > 0.0 else None
    trade_spend = promo_units * funding_per_unit + fees

    return EventEconomics(
        unit_margin=unit_margin,
        funding_per_unit=funding_per_unit,
        incremental_volume=inc_vol,
        incremental_gross_profit=igp,
        promo_cost=promo_cost,
        net_profit=net_profit,
        roi=roi,
        trade_spend=trade_spend,
    )


def compute_event_economics_from_prices(
    regular_price: float,
    wholesale_price: float,
    unit_cost: float,
    depth: float,
    funding_share: float,
    baseline_units: float,
    promo_units: float,
    fees: float,
    dip_units: float = 0.0,
    cannibalization_margin_lost: float = 0.0,
) -> EventEconomics:
    """Convenience wrapper deriving unit_margin (W - C) and funding_per_unit (s * d * P)."""
    unit_margin = wholesale_price - unit_cost
    funding_per_unit = funding_share * depth * regular_price
    return compute_event_economics(
        unit_margin=unit_margin,
        funding_per_unit=funding_per_unit,
        baseline_units=baseline_units,
        promo_units=promo_units,
        fees=fees,
        dip_units=dip_units,
        cannibalization_margin_lost=cannibalization_margin_lost,
    )
