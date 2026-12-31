"""Typed configuration loader backed by config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from pydantic import BaseModel, Field, field_validator


DEFAULT_CONFIG_PATH = Path("config.yaml")


class DataConfig(BaseModel):
    start_date: str
    n_weeks: int = Field(gt=0)
    n_skus: int = Field(gt=0)
    n_retailers: int = Field(gt=0)
    stores_per_retailer: int = Field(gt=0)
    holdout_store_fraction: float = Field(ge=0.0, lt=0.5)
    output_dir: str = "data/generated"
    ground_truth_dir: str = "data/ground_truth"
    contracts_dir: str = "data/contracts"
    reviews_dir: str = "data/reviews"
    sqlite_path: str = "data/generated/promo_planner.db"
    n_review_docs: int = Field(default=18, ge=1)


class RetailerConfig(BaseModel):
    id: str
    name: str
    tier: str
    funding_share: float = Field(gt=0.0, le=1.0)
    margin_floor: float = Field(ge=0.0, lt=1.0)
    quarterly_budget_inr: float = Field(gt=0.0)
    slot_limit_per_week: int = Field(gt=0)
    max_events_per_sku_quarter: int = Field(gt=0)
    min_gap_weeks: int = Field(ge=1)
    allowed_depths: List[float]
    display_fee_inr: float = Field(ge=0.0)
    feature_fee_inr: float = Field(ge=0.0)
    blackout_weeks_in_quarter: List[int] = Field(default_factory=list)
    elasticity_offset: float = 0.0

    @field_validator("allowed_depths")
    @classmethod
    def check_depths(cls, depths: List[float]) -> List[float]:
        if not depths:
            raise ValueError("allowed_depths must not be empty")
        for d in depths:
            if not (0.0 < d < 1.0):
                raise ValueError(f"depth {d} must be strictly between 0 and 1")
        return sorted(depths)


class CategoryConfig(BaseModel):
    name: str
    brands: List[str]
    packs: List[str]
    price_range_inr: Tuple[float, float]
    retail_margin_range: Tuple[float, float]
    mfg_margin_range: Tuple[float, float]
    base_weekly_units_range: Tuple[float, float]
    own_elasticity_mean: float = Field(lt=0.0)
    own_elasticity_std: float = Field(gt=0.0)
    cross_elasticity_mean: float = Field(ge=0.0)
    seasonality_amp: float = Field(ge=0.0)
    seasonality_phase_week: int = Field(ge=0, lt=53)


class EffectsConfig(BaseModel):
    display_log_lift_mean: float = Field(ge=0.0)
    feature_log_lift_mean: float = Field(ge=0.0)
    mechanic_log_lift: Dict[str, float]
    post_promo_dip_lag1_ratio: float = Field(ge=0.0)
    post_promo_dip_lag2_ratio: float = Field(ge=0.0)
    competitor_elasticity_mean: float = Field(ge=0.0)
    trend_per_year: float = 0.0
    demand_noise_sigma: float = Field(ge=0.0)
    promo_base_prob: float = Field(gt=0.0, lt=1.0)
    confounding_strength: float = 0.0
    shipment_noise_sigma: float = Field(ge=0.0)
    planner_forecast_noise_sigma: float = Field(ge=0.0)
    planner_lift_bias: float = 0.0


class OptimizerConfig(BaseModel):
    risk_aversion_lambda: float = Field(ge=0.0)
    max_solver_seconds: int = Field(gt=0)
    max_check_rounds: int = Field(gt=0, le=10)
    new_flavor_bonus_inr: float = Field(default=5000.0, ge=0.0)


class AppConfig(BaseModel):
    seed: int = 42
    data: DataConfig
    retailers: List[RetailerConfig]
    categories: List[CategoryConfig]
    effects: EffectsConfig
    optimizer: OptimizerConfig
    new_flavor_skus: List[str] = Field(default_factory=list)

    @field_validator("retailers")
    @classmethod
    def check_retailers(cls, retailers: List[RetailerConfig]) -> List[RetailerConfig]:
        if not retailers:
            raise ValueError("At least one retailer must be configured")
        return retailers

    def active_retailers(self) -> List[RetailerConfig]:
        """Return exactly data.n_retailers entries, scaling cleanly for smaller configs."""
        if self.data.n_retailers > len(self.retailers):
            raise ValueError(
                f"data.n_retailers ({self.data.n_retailers}) exceeds configured retailers ({len(self.retailers)})"
            )
        return self.retailers[: self.data.n_retailers]


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate config.yaml."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)
