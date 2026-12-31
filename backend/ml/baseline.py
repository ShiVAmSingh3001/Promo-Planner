"""LightGBM baseline demand forecast model (SKU, store, week level).

Anti-leakage design (SPEC section 8.1):
- Trains ONLY on clean weeks (neither promo nor within 2 weeks after a promo).
- Blanks BOTH promo weeks and the 2 post-promo dip weeks before building lags.
- Uses lags at 13, 26, and 52 weeks and rolling means ending 13 weeks before,
  matching a quarter-ahead (13-week) planning horizon.
- Uses expanding time-series folds (never random K-fold) for out-of-fold
  predictions feeding the uplift model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd


CAT_COLS = ["sku", "category", "retailer", "store", "holiday_name"]
FEATURE_COLS = [
    "week_of_year",
    "woy_sin",
    "woy_cos",
    "is_holiday",
    "days_to_next_holiday",
    "regular_price",
    "sku",
    "category",
    "retailer",
    "store",
    "holiday_name",
    "lag_13",
    "lag_26",
    "lag_52",
    "roll_mean_4_end13",
    "roll_mean_13_end13",
    "roll_mean_26_end13",
]


@dataclass
class BaselineModel:
    model: lgb.Booster
    category_maps: Dict[str, Dict[str, int]]
    max_train_week: int
    feature_cols: List[str]

    def predict(self, feat_df: pd.DataFrame) -> np.ndarray:
        X = _encode_features(feat_df, self.category_maps)[self.feature_cols]
        preds = self.model.predict(X)
        return np.clip(np.asarray(preds, dtype=float), 0.1, None)


def build_category_maps(
    products_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
) -> Dict[str, Dict[str, int]]:
    return {
        "sku": {v: i for i, v in enumerate(sorted(products_df["sku"].unique()))},
        "category": {v: i for i, v in enumerate(sorted(products_df["category"].unique()))},
        "retailer": {v: i for i, v in enumerate(sorted(stores_df["retailer"].unique()))},
        "store": {v: i for i, v in enumerate(sorted(stores_df["store"].unique()))},
        "holiday_name": {v: i for i, v in enumerate(sorted(holidays_df["holiday_name"].astype(str).unique()))},
    }


def _encode_features(df: pd.DataFrame, category_maps: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    out = df.copy()
    for col in CAT_COLS:
        cmap = category_maps[col]
        out[col] = out[col].astype(str).map(cmap).fillna(-1).astype("category")
    return out


def build_baseline_features(
    sales_df: pd.DataFrame,
    products_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
    forecast_origin_week: Optional[int] = None,
) -> pd.DataFrame:
    """Build planning-safe features for every (store, sku, week) row.

    If forecast_origin_week is provided, observed units at week >= forecast_origin_week
    are masked to NaN BEFORE building any lags or rolling features, guaranteeing zero
    leakage from future data.
    """
    df = sales_df[
        ["week", "retailer", "store", "sku", "units", "regular_price", "depth"]
    ].copy()
    df = df.merge(products_df[["sku", "category"]], on="sku", how="left")
    df = df.merge(
        holidays_df[["week", "holiday_name", "is_holiday", "days_to_next_holiday"]],
        on="week",
        how="left",
    )
    df = df.sort_values(["store", "sku", "week"]).reset_index(drop=True)

    # Identify promo and 2-week post-promo dip rows per (store, sku)
    grp = df.groupby(["store", "sku"], sort=False)
    is_promo = (df["depth"] > 0).astype(np.int8)
    lag1_promo = grp["depth"].shift(1).fillna(0.0) > 0
    lag2_promo = grp["depth"].shift(2).fillna(0.0) > 0
    is_dip = (lag1_promo | lag2_promo).astype(np.int8)
    df["is_clean"] = ((is_promo == 0) & (is_dip == 0)).astype(np.int8)

    # Blank promo weeks, dip weeks, AND any weeks >= forecast_origin_week before lag creation
    units_clean = df["units"].astype(float).where(df["is_clean"] == 1, np.nan)
    if forecast_origin_week is not None:
        units_clean = units_clean.where(df["week"] < forecast_origin_week, np.nan)
    df["units_clean"] = units_clean

    cgrp = df.groupby(["store", "sku"], sort=False)["units_clean"]
    df["lag_13"] = cgrp.shift(13)
    df["lag_26"] = cgrp.shift(26)
    df["lag_52"] = cgrp.shift(52)

    # Shift by 13 weeks first so rolling windows strictly end 13 weeks prior to target week
    shifted_13 = cgrp.shift(13)
    df["roll_mean_4_end13"] = shifted_13.groupby([df["store"], df["sku"]], sort=False).transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    )
    df["roll_mean_13_end13"] = shifted_13.groupby([df["store"], df["sku"]], sort=False).transform(
        lambda s: s.rolling(13, min_periods=1).mean()
    )
    df["roll_mean_26_end13"] = shifted_13.groupby([df["store"], df["sku"]], sort=False).transform(
        lambda s: s.rolling(26, min_periods=1).mean()
    )

    df["week_of_year"] = (df["week"] % 52).astype(int)
    df["woy_sin"] = np.sin(2.0 * math.pi * df["week_of_year"] / 52.0)
    df["woy_cos"] = np.cos(2.0 * math.pi * df["week_of_year"] / 52.0)
    df["is_holiday"] = df["is_holiday"].astype(int)
    df["holiday_name"] = df["holiday_name"].fillna("none").astype(str)

    return df


def fit_baseline_model(
    feat_df: pd.DataFrame,
    category_maps: Dict[str, Dict[str, int]],
    train_end_week_exclusive: int,
    seed: int = 42,
    n_estimators: int = 220,
) -> BaselineModel:
    """Fit LightGBM Poisson baseline on clean weeks strictly before train_end_week_exclusive."""
    train = feat_df[
        (feat_df["week"] < train_end_week_exclusive) & (feat_df["is_clean"] == 1)
    ].copy()
    if train.empty:
        raise ValueError(f"No clean training rows before week {train_end_week_exclusive}")

    X = _encode_features(train, category_maps)[FEATURE_COLS]
    y = train["units"].to_numpy(dtype=float)

    dtrain = lgb.Dataset(X, label=y, categorical_feature=CAT_COLS, free_raw_data=True)
    params = {
        "objective": "poisson",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "seed": seed,
        "num_threads": -1,
        "verbose": -1,
    }
    booster = lgb.train(params, dtrain, num_boost_round=n_estimators)
    return BaselineModel(
        model=booster,
        category_maps=category_maps,
        max_train_week=train_end_week_exclusive - 1,
        feature_cols=list(FEATURE_COLS),
    )


def expanding_oof_baseline_predictions(
    feat_df: pd.DataFrame,
    category_maps: Dict[str, Dict[str, int]],
    min_train_weeks: int = 52,
    block_weeks: int = 13,
    max_week_exclusive: Optional[int] = None,
    seed: int = 42,
    n_estimators: int = 180,
) -> pd.DataFrame:
    """Produce expanding time-series out-of-fold baseline predictions (never random K-fold).

    Every block [t, t + block_weeks) is predicted by a model trained strictly on
    clean rows with week < t.
    """
    end_w = int(feat_df["week"].max()) + 1 if max_week_exclusive is None else max_week_exclusive
    preds_parts: List[pd.DataFrame] = []

    for origin in range(min_train_weeks, end_w, block_weeks):
        block_end = min(origin + block_weeks, end_w)
        block = feat_df[(feat_df["week"] >= origin) & (feat_df["week"] < block_end)].copy()
        if block.empty:
            continue
        model = fit_baseline_model(
            feat_df=feat_df,
            category_maps=category_maps,
            train_end_week_exclusive=origin,
            seed=seed,
            n_estimators=n_estimators,
        )
        block_pred = block[["week", "retailer", "store", "sku", "units", "is_clean"]].copy()
        block_pred["baseline_pred"] = model.predict(block)
        block_pred["oof_origin"] = origin
        preds_parts.append(block_pred)

    if not preds_parts:
        return pd.DataFrame(
            columns=["week", "retailer", "store", "sku", "units", "is_clean", "baseline_pred", "oof_origin"]
        )
    return pd.concat(preds_parts, ignore_index=True)


def aggregate_retailer_sku_week(
    baseline_preds_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    include_holdout: bool = False,
) -> pd.DataFrame:
    """Aggregate store-level baseline predictions to (retailer, sku, week)."""
    df = baseline_preds_df.copy()
    if not include_holdout:
        treated_stores = set(stores_df.loc[~stores_df["is_holdout"], "store"].tolist())
        df = df[df["store"].isin(treated_stores)]
    return (
        df.groupby(["retailer", "sku", "week"], as_index=False)
        .agg(baseline_units=("baseline_pred", "sum"), n_stores=("store", "nunique"))
    )
