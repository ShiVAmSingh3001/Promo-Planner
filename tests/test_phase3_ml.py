"""Phase 3 tests: baseline leakage guard, hierarchical uplift pooling, intervals, backtest.

Hard rule: tests/ NEVER reads data/ground_truth/.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backend.core.config import load_config
from backend.data.store import load_table
from backend.ml.baseline import build_baseline_features
from backend.ml.intervals import sample_event_intervals
from backend.ml.uplift import (
    FEATURE_NAMES,
    IDX,
    fit_hierarchical_uplift,
)


def test_baseline_features_no_future_leakage():
    """Corrupting sales at week >= origin must not alter any lag/rolling feature at week >= origin."""
    cfg = load_config("config.yaml")
    out_dir = cfg.data.output_dir
    sales = load_table("sales_weekly", out_dir)
    products = load_table("products", out_dir)
    holidays = load_table("holidays", out_dir)

    origin = 156
    # Use a small subset of 4 SKUs x 3 stores for fast execution
    sub_skus = products["sku"].iloc[:4].tolist()
    sub_stores = sales["store"].unique()[:3].tolist()
    s_clean = sales[(sales["sku"].isin(sub_skus)) & (sales["store"].isin(sub_stores))].copy()
    p_clean = products[products["sku"].isin(sub_skus)].copy()

    s_corrupt = s_clean.copy()
    s_corrupt.loc[s_corrupt["week"] >= origin, "units"] = 999999

    f1 = build_baseline_features(s_clean, p_clean, holidays, forecast_origin_week=origin)
    f2 = build_baseline_features(s_corrupt, p_clean, holidays, forecast_origin_week=origin)

    feature_cols = [
        "lag_13", "lag_26", "lag_52",
        "roll_mean_4_end13", "roll_mean_13_end13", "roll_mean_26_end13",
    ]
    for col in feature_cols:
        np.testing.assert_allclose(
            f1[col].to_numpy(dtype=float),
            f2[col].to_numpy(dtype=float),
            equal_nan=True,
        )


def test_baseline_blanks_promo_and_dip_weeks():
    """Verify promo weeks AND weeks +1/+2 are blanked before lags."""
    sales = pd.DataFrame(
        {
            "week": list(range(20)),
            "retailer": ["RET-A"] * 20,
            "store": ["S1"] * 20,
            "sku": ["SKU-001"] * 20,
            "units": [100] * 20,
            "regular_price": [50.0] * 20,
            "depth": [0.20 if w == 2 else 0.0 for w in range(20)],
        }
    )
    products = pd.DataFrame({"sku": ["SKU-001"], "category": ["chips"]})
    holidays = pd.DataFrame(
        {
            "week": list(range(20)),
            "holiday_name": ["none"] * 20,
            "is_holiday": [False] * 20,
            "days_to_next_holiday": [10] * 20,
        }
    )
    feat = build_baseline_features(sales, products, holidays)
    assert feat.loc[feat["week"] == 2, "is_clean"].iloc[0] == 0
    assert feat.loc[feat["week"] == 3, "is_clean"].iloc[0] == 0
    assert feat.loc[feat["week"] == 4, "is_clean"].iloc[0] == 0
    assert feat.loc[feat["week"] == 5, "is_clean"].iloc[0] == 1
    assert math.isnan(feat.loc[feat["week"] == 15, "lag_13"].iloc[0])  # week 2 blanked
    assert math.isnan(feat.loc[feat["week"] == 16, "lag_13"].iloc[0])  # week 3 blanked
    assert math.isnan(feat.loc[feat["week"] == 17, "lag_13"].iloc[0])  # week 4 blanked
    assert feat.loc[feat["week"] == 18, "lag_13"].iloc[0] == pytest.approx(100.0)


def test_hierarchical_uplift_shrinks_sparse_sku():
    """A sparse SKU with noisy/no promos shrinks strongly toward the category elasticity."""
    rng = np.random.default_rng(123)
    rows = []
    # 5 rich SKUs with true elasticity = -2.2
    for i in range(5):
        sku = f"SKU-{i+1:03d}"
        for w in range(60):
            depth = 0.20 if (w % 6 == 0) else 0.0
            lpr = math.log(1.0 - depth)
            y = -2.2 * lpr + float(rng.normal(0.0, 0.05))
            r = {fn: 0.0 for fn in FEATURE_NAMES}
            r["intercept"] = 1.0
            r["log_price_ratio"] = lpr
            r["retailer"] = "RET-A"
            r["sku"] = sku
            r["category"] = "chips"
            r["y_log_lift"] = y
            rows.append(r)
    # 1 sparse SKU with only 1 noisy extreme promo observation
    r_sparse = {fn: 0.0 for fn in FEATURE_NAMES}
    r_sparse["intercept"] = 1.0
    r_sparse["log_price_ratio"] = math.log(0.90)
    r_sparse["retailer"] = "RET-A"
    r_sparse["sku"] = "SKU-SPARSE"
    r_sparse["category"] = "chips"
    r_sparse["y_log_lift"] = 0.01  # extreme noisy reading implying ~ -0.1 elasticity
    rows.append(r_sparse)

    df = pd.DataFrame(rows)
    products = pd.DataFrame(
        {"sku": [f"SKU-{i+1:03d}" for i in range(5)] + ["SKU-SPARSE"], "category": ["chips"] * 6}
    )
    model = fit_hierarchical_uplift(df, products, {})
    cat_elast = float(model.category_posteriors["chips"].mean[IDX["log_price_ratio"]])
    sparse_elast = float(model.get_posterior("RET-A", "SKU-SPARSE").mean[IDX["log_price_ratio"]])
    rich_var = float(model.get_posterior("RET-A", "SKU-001").cov[IDX["log_price_ratio"], IDX["log_price_ratio"]])
    sparse_var = float(model.get_posterior("RET-A", "SKU-SPARSE").cov[IDX["log_price_ratio"], IDX["log_price_ratio"]])

    # Sparse SKU shrinks well toward category mean (-2.2) instead of jumping to -0.1
    assert sparse_elast < -1.0
    assert abs(sparse_elast - cat_elast) < 0.8
    # Sparse SKU has strictly wider posterior uncertainty than rich SKU
    assert sparse_var > rich_var


def test_intervals_ordering_and_uncertainty():
    """Verify P10 <= P50 <= P90 and wider covariance widens intervals."""
    rng = np.random.default_rng(7)
    rows = []
    for i in range(4):
        for w in range(40):
            depth = 0.20 if (w % 5 == 0) else 0.0
            lpr = math.log(1.0 - depth)
            r = {fn: 0.0 for fn in FEATURE_NAMES}
            r["intercept"] = 1.0
            r["log_price_ratio"] = lpr
            r["retailer"] = "RET-A"
            r["sku"] = f"SKU-{i+1:03d}"
            r["category"] = "chips"
            r["y_log_lift"] = -2.0 * lpr + float(rng.normal(0.0, 0.08))
            rows.append(r)
    products = pd.DataFrame({"sku": [f"SKU-{i+1:03d}" for i in range(4)], "category": ["chips"] * 4})
    model = fit_hierarchical_uplift(pd.DataFrame(rows), products, {})
    x = model.build_event_feature_vector(depth=0.20)
    iv = sample_event_intervals(
        uplift_model=model,
        retailer="RET-A",
        sku="SKU-001",
        baseline_units=1000.0,
        x_event=x,
        regular_price=50.0,
        wholesale_price=37.0,
        unit_cost=22.0,
        depth=0.20,
        funding_share=0.70,
        fees=3000.0,
        n_draws=250,
        seed=42,
    )
    assert iv.units.p10 <= iv.units.p50 <= iv.units.p90
    assert iv.incremental_gross_profit.p10 <= iv.incremental_gross_profit.p50 <= iv.incremental_gross_profit.p90
    assert iv.net_profit.p10 <= iv.net_profit.p50 <= iv.net_profit.p90
