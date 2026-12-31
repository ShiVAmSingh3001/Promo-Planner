"""Monte Carlo prediction intervals for promo units, IGP, net profit, and ROI."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel

from backend.core.money import compute_event_economics_from_prices
from backend.ml.uplift import UpliftModel


class IntervalSummary(BaseModel):
    p10: float
    p50: float
    p90: float
    mean: float
    std: float


class EventForecastIntervals(BaseModel):
    units: IntervalSummary
    incremental_gross_profit: IntervalSummary
    net_profit: IntervalSummary
    roi: IntervalSummary


def _summarize(arr: np.ndarray) -> IntervalSummary:
    if arr.size == 0:
        return IntervalSummary(p10=0.0, p50=0.0, p90=0.0, mean=0.0, std=0.0)
    return IntervalSummary(
        p10=float(np.percentile(arr, 10)),
        p50=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)),
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
    )


def sample_event_intervals(
    uplift_model: UpliftModel,
    retailer: str,
    sku: str,
    baseline_units: float,
    x_event: np.ndarray,
    regular_price: float,
    wholesale_price: float,
    unit_cost: float,
    depth: float,
    funding_share: float,
    fees: float,
    dip_units_mean: float = 0.0,
    cannib_margin_lost_mean: float = 0.0,
    n_draws: int = 300,
    seed: int = 42,
    include_obs_noise: bool = True,
) -> EventForecastIntervals:
    """Draw posterior coefficient samples + resampled residuals for P10/P50/P90."""
    rng = np.random.default_rng(seed)
    post = uplift_model.get_posterior(retailer, sku)
    # Guarantee positive semi-definite covariance for sampling
    cov = 0.5 * (post.cov + post.cov.T) + np.eye(len(post.mean)) * 1e-9
    betas = rng.multivariate_normal(post.mean, cov, size=n_draws)

    log_lifts = betas @ x_event
    if include_obs_noise and uplift_model.residual_pool.size > 0:
        eps = rng.choice(uplift_model.residual_pool, size=n_draws, replace=True)
        log_lifts = log_lifts + eps

    log_lifts = np.clip(log_lifts, -3.0, 3.0)
    unit_draws = np.maximum(0.0, (baseline_units + 1.0) * np.exp(log_lifts) - 1.0)

    igp_draws = np.zeros(n_draws, dtype=float)
    net_draws = np.zeros(n_draws, dtype=float)
    roi_draws = []

    for i in range(n_draws):
        econ = compute_event_economics_from_prices(
            regular_price=regular_price,
            wholesale_price=wholesale_price,
            unit_cost=unit_cost,
            depth=depth,
            funding_share=funding_share,
            baseline_units=baseline_units,
            promo_units=float(unit_draws[i]),
            fees=fees,
            dip_units=dip_units_mean,
            cannibalization_margin_lost=cannib_margin_lost_mean,
        )
        igp_draws[i] = econ.incremental_gross_profit
        net_draws[i] = econ.net_profit
        if econ.roi is not None:
            roi_draws.append(econ.roi)

    return EventForecastIntervals(
        units=_summarize(unit_draws),
        incremental_gross_profit=_summarize(igp_draws),
        net_profit=_summarize(net_draws),
        roi=_summarize(np.array(roi_draws, dtype=float)),
    )
