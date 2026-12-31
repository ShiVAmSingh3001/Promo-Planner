"""Shared Pydantic schemas used at data, model, optimizer, and API boundaries."""

from __future__ import annotations

from datetime import date
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


Mechanic = Literal["none", "price_off", "bundle", "bogo_equiv"]


class ProductRecord(BaseModel):
    sku: str
    name: str
    category: str
    brand: str
    pack: str
    regular_price: float = Field(gt=0.0)
    wholesale_price: float = Field(gt=0.0)
    unit_cost: float = Field(gt=0.0)
    substitute_group: str


class StoreRecord(BaseModel):
    store: str
    retailer: str
    city: str
    format: str
    is_holdout: bool


class HolidayRecord(BaseModel):
    week: int = Field(ge=0)
    week_start: date
    holiday_name: str
    is_holiday: bool
    holiday_lift_flag: float = 0.0
    days_to_next_holiday: int = Field(ge=0)


class SalesWeeklyRecord(BaseModel):
    week: int = Field(ge=0)
    week_start: date
    retailer: str
    store: str
    sku: str
    units: int = Field(ge=0)
    price: float = Field(gt=0.0)
    regular_price: float = Field(gt=0.0)
    mechanic: Mechanic
    depth: float = Field(ge=0.0, lt=1.0)
    display: int = Field(ge=0, le=1)
    feature: int = Field(ge=0, le=1)
    competitor_price: float = Field(gt=0.0)


class ShipmentRecord(BaseModel):
    week: int = Field(ge=0)
    week_start: date
    retailer: str
    sku: str
    units: int = Field(ge=0)


class EventHistoryRecord(BaseModel):
    event_id: str
    week: int = Field(ge=0)
    week_start: date
    year_num: int = Field(ge=1)
    quarter_num: int = Field(ge=1, le=4)
    week_in_quarter: int = Field(ge=1, le=13)
    retailer: str
    sku: str
    category: str
    mechanic: Mechanic
    depth: float = Field(gt=0.0, lt=1.0)
    display: int = Field(ge=0, le=1)
    feature: int = Field(ge=0, le=1)
    regular_price: float = Field(gt=0.0)
    wholesale_price: float = Field(gt=0.0)
    unit_cost: float = Field(gt=0.0)
    funding_share: float = Field(gt=0.0, le=1.0)
    fees_inr: float = Field(ge=0.0)
    promo_units_total: int = Field(ge=0)
    n_promoted_stores: int = Field(gt=0)


class PlannerForecastRecord(BaseModel):
    event_id: str
    week: int = Field(ge=0)
    retailer: str
    sku: str
    planner_units_forecast: float = Field(ge=0.0)
    planner_lift_pct: float
    basis: str


class ContractTerms(BaseModel):
    retailer_id: str
    retailer_name: str
    effective_quarter: str
    quarterly_budget_inr: float = Field(gt=0.0)
    slot_limit_per_week: int = Field(gt=0)
    margin_floor: float = Field(ge=0.0, lt=1.0)
    funding_share: float = Field(gt=0.0, le=1.0)
    allowed_depths: List[float]
    display_fee_inr: float = Field(ge=0.0)
    feature_fee_inr: float = Field(ge=0.0)
    blackout_weeks_in_quarter: List[int]
    max_events_per_sku_quarter: int = Field(gt=0)
    min_gap_weeks: int = Field(ge=1)
    verified: bool = False
    source_file: Optional[str] = None
