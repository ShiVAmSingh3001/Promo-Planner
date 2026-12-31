"""Empirical Bayes hierarchical log-log promo uplift model (closed-form NumPy).

Hierarchy: Global -> Category -> (Retailer, SKU).
Sparse SKUs borrow strength from their category mean; posterior covariance
Sigma_post feeds Monte Carlo intervals (intervals.py) and optimizer risk penalty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


FEATURE_NAMES: List[str] = [
    "intercept",
    "log_price_ratio",         # < 0 on promo -> negative own-price elasticity
    "display",                 # 0/1 -> positive
    "feature",                 # 0/1 -> positive
    "mech_bundle",             # 0/1 -> positive
    "mech_bogo_equiv",         # 0/1 -> positive
    "sister_log_price_ratio",  # < 0 when sister promoted -> positive cross-price elasticity
    "lead1_discount_log",      # >= 0 -> sanity check (expected near 0)
    "lag1_discount_log",       # >= 0 -> post-promo dip wk+1 (expected <= 0)
    "lag2_discount_log",       # >= 0 -> post-promo dip wk+2 (expected <= 0)
    "comp_log_price_ratio",    # competitor price ratio -> positive
]

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


@dataclass
class PosteriorParams:
    mean: np.ndarray
    cov: np.ndarray


@dataclass
class UpliftModel:
    global_mean: np.ndarray
    category_posteriors: Dict[str, PosteriorParams]
    sku_retailer_posteriors: Dict[Tuple[str, str], PosteriorParams]
    sku_to_category: Dict[str, str]
    sigma_resid: float
    tau_sku: np.ndarray
    n_obs_by_key: Dict[Tuple[str, str], int]
    n_promo_obs_by_key: Dict[Tuple[str, str], int]
    comp_ref_price: Dict[Tuple[str, str], float]
    residual_pool: np.ndarray

    def get_posterior(self, retailer: str, sku: str) -> PosteriorParams:
        key = (retailer, sku)
        if key in self.sku_retailer_posteriors:
            return self.sku_retailer_posteriors[key]
        cat = self.sku_to_category.get(sku)
        if cat and cat in self.category_posteriors:
            return self.category_posteriors[cat]
        p = len(FEATURE_NAMES)
        return PosteriorParams(mean=self.global_mean.copy(), cov=np.eye(p) * 0.25)

    def build_event_feature_vector(
        self,
        depth: float,
        display: int = 0,
        feature: int = 0,
        mechanic: str = "price_off",
        sister_log_price_ratio: float = 0.0,
        lead1_discount_log: float = 0.0,
        lag1_discount_log: float = 0.0,
        lag2_discount_log: float = 0.0,
        comp_log_price_ratio: float = 0.0,
    ) -> np.ndarray:
        x = np.zeros(len(FEATURE_NAMES), dtype=float)
        x[IDX["intercept"]] = 1.0
        x[IDX["log_price_ratio"]] = math.log(max(1.0 - depth, 0.05))
        x[IDX["display"]] = float(display)
        x[IDX["feature"]] = float(feature)
        x[IDX["mech_bundle"]] = 1.0 if mechanic == "bundle" else 0.0
        x[IDX["mech_bogo_equiv"]] = 1.0 if mechanic == "bogo_equiv" else 0.0
        x[IDX["sister_log_price_ratio"]] = float(sister_log_price_ratio)
        x[IDX["lead1_discount_log"]] = float(lead1_discount_log)
        x[IDX["lag1_discount_log"]] = float(lag1_discount_log)
        x[IDX["lag2_discount_log"]] = float(lag2_discount_log)
        x[IDX["comp_log_price_ratio"]] = float(comp_log_price_ratio)
        return x

    def predict_log_lift(self, retailer: str, sku: str, x: np.ndarray) -> float:
        post = self.get_posterior(retailer, sku)
        return float(x @ post.mean)

    def predict_dip_fraction(self, retailer: str, sku: str, depth: float) -> Tuple[float, float]:
        """Expected fractional demand loss in weeks +1 and +2 caused by a promo of `depth`."""
        disc_log = -math.log(max(1.0 - depth, 0.05))
        post = self.get_posterior(retailer, sku)
        dip1_log = min(0.0, float(post.mean[IDX["lag1_discount_log"]] * disc_log))
        dip2_log = min(0.0, float(post.mean[IDX["lag2_discount_log"]] * disc_log))
        return 1.0 - math.exp(dip1_log), 1.0 - math.exp(dip2_log)

    def predict_sister_cannib_fraction(
        self, retailer: str, sister_sku: str, promoted_depth: float, n_sister_partners: int = 1
    ) -> float:
        """Expected fractional demand loss on `sister_sku` when a substitute promotes."""
        if promoted_depth <= 0 or n_sister_partners <= 0:
            return 0.0
        post = self.get_posterior(retailer, sister_sku)
        cross_elast = max(0.0, float(post.mean[IDX["sister_log_price_ratio"]]))
        log_pr = math.log(max(1.0 - promoted_depth, 0.05)) / float(n_sister_partners)
        cannib_log = min(0.0, cross_elast * log_pr)
        return 1.0 - math.exp(cannib_log)

    def elasticity_table(self) -> pd.DataFrame:
        rows = []
        for (ret, sku), post in sorted(self.sku_retailer_posteriors.items()):
            rows.append(
                {
                    "retailer": ret,
                    "sku": sku,
                    "category": self.sku_to_category.get(sku, ""),
                    "n_obs": self.n_obs_by_key.get((ret, sku), 0),
                    "n_promo_obs": self.n_promo_obs_by_key.get((ret, sku), 0),
                    "own_elasticity": round(float(post.mean[IDX["log_price_ratio"]]), 4),
                    "own_elasticity_std": round(float(math.sqrt(max(0.0, post.cov[IDX["log_price_ratio"], IDX["log_price_ratio"]]))), 4),
                    "display_coef": round(float(post.mean[IDX["display"]]), 4),
                    "feature_coef": round(float(post.mean[IDX["feature"]]), 4),
                    "cross_price_coef": round(float(post.mean[IDX["sister_log_price_ratio"]]), 4),
                    "lead1_coef": round(float(post.mean[IDX["lead1_discount_log"]]), 4),
                    "lag1_dip_coef": round(float(post.mean[IDX["lag1_discount_log"]]), 4),
                    "lag2_dip_coef": round(float(post.mean[IDX["lag2_discount_log"]]), 4),
                    "comp_coef": round(float(post.mean[IDX["comp_log_price_ratio"]]), 4),
                }
            )
        return pd.DataFrame(rows)

    def sanity_checks(self) -> Dict[str, object]:
        """Flag elasticity/dip/lead signs or ranges for the category team."""
        tbl = self.elasticity_table()
        warnings: List[str] = []
        bad_own = tbl[(tbl["own_elasticity"] >= 0.0) | (tbl["own_elasticity"] < -5.0)]
        for _, r in bad_own.iterrows():
            warnings.append(f"{r['retailer']} {r['sku']}: own_elasticity={r['own_elasticity']} out of [-5, 0)")

        bad_dip1 = tbl[tbl["lag1_dip_coef"] > 0.05]
        for _, r in bad_dip1.iterrows():
            warnings.append(f"{r['retailer']} {r['sku']}: positive lag1_dip_coef={r['lag1_dip_coef']}")

        bad_dip2 = tbl[tbl["lag2_dip_coef"] > 0.05]
        for _, r in bad_dip2.iterrows():
            warnings.append(f"{r['retailer']} {r['sku']}: positive lag2_dip_coef={r['lag2_dip_coef']}")

        return {
            "n_pairs": len(tbl),
            "own_elasticity_mean": round(float(tbl["own_elasticity"].mean()), 4),
            "own_elasticity_range": [round(float(tbl["own_elasticity"].min()), 4), round(float(tbl["own_elasticity"].max()), 4)],
            "n_negative_own_elasticity": int((tbl["own_elasticity"] < 0).sum()),
            "display_mean": round(float(tbl["display_coef"].mean()), 4),
            "feature_mean": round(float(tbl["feature_coef"].mean()), 4),
            "cross_price_mean": round(float(tbl["cross_price_coef"].mean()), 4),
            "lead1_mean": round(float(tbl["lead1_coef"].mean()), 4),
            "lag1_dip_mean": round(float(tbl["lag1_dip_coef"].mean()), 4),
            "lag2_dip_mean": round(float(tbl["lag2_dip_coef"].mean()), 4),
            "comp_mean": round(float(tbl["comp_coef"].mean()), 4),
            "warnings": warnings,
        }


def build_uplift_dataset(
    sales_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    products_df: pd.DataFrame,
    baseline_ret_sku_wk: pd.DataFrame,
    max_week_exclusive: Optional[int] = None,
    comp_ref_price: Optional[Dict[Tuple[str, str], float]] = None,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], float]]:
    """Construct (retailer, sku, week) uplift design table over non-holdout stores."""
    treated_stores = set(stores_df.loc[~stores_df["is_holdout"], "store"].tolist())
    df = sales_df[sales_df["store"].isin(treated_stores)].copy()
    if max_week_exclusive is not None:
        df = df[df["week"] < max_week_exclusive].copy()

    # Aggregate treated stores to (retailer, sku, week)
    agg = (
        df.groupby(["retailer", "sku", "week"], as_index=False)
        .agg(
            actual_units=("units", "sum"),
            price=("price", "mean"),
            regular_price=("regular_price", "first"),
            depth=("depth", "max"),
            display=("display", "max"),
            feature=("feature", "max"),
            mechanic=("mechanic", "first"),
            competitor_price=("competitor_price", "mean"),
        )
    )
    agg = agg.merge(
        products_df[["sku", "category", "substitute_group"]], on="sku", how="left"
    )
    agg = agg.sort_values(["retailer", "sku", "week"]).reset_index(drop=True)

    # Competitor reference price computed strictly on this window (no future peeking)
    if comp_ref_price is None:
        comp_ref_price = (
            agg.groupby(["retailer", "sku"])["competitor_price"]
            .quantile(0.95)
            .to_dict()
        )

    agg["log_price_ratio"] = np.log(np.maximum(agg["price"], 0.01) / agg["regular_price"])
    agg["mech_bundle"] = (agg["mechanic"] == "bundle").astype(float)
    agg["mech_bogo_equiv"] = (agg["mechanic"] == "bogo_equiv").astype(float)

    # Compute sister SKU mean log_price_ratio per (retailer, substitute_group, week)
    grp_stats = (
        agg.groupby(["retailer", "substitute_group", "week"], as_index=False)
        .agg(grp_sum_lpr=("log_price_ratio", "sum"), grp_cnt=("log_price_ratio", "count"))
    )
    agg = agg.merge(grp_stats, on=["retailer", "substitute_group", "week"], how="left")
    denom = (agg["grp_cnt"] - 1).clip(lower=1)
    agg["sister_log_price_ratio"] = np.where(
        agg["grp_cnt"] > 1,
        (agg["grp_sum_lpr"] - agg["log_price_ratio"]) / denom,
        0.0,
    )

    # Lead/lag discount logs within (retailer, sku); boundary lead is strictly 0.0
    g_lpr = agg.groupby(["retailer", "sku"], sort=False)["log_price_ratio"]
    agg["lead1_discount_log"] = -g_lpr.shift(-1).fillna(0.0)
    agg["lag1_discount_log"] = -g_lpr.shift(1).fillna(0.0)
    agg["lag2_discount_log"] = -g_lpr.shift(2).fillna(0.0)

    # Competitor price ratio
    ref_arr = np.array(
        [comp_ref_price.get((r, s), cp) for r, s, cp in zip(agg["retailer"], agg["sku"], agg["competitor_price"])],
        dtype=float,
    )
    agg["comp_log_price_ratio"] = np.log(np.maximum(agg["competitor_price"].to_numpy(), 0.01) / np.maximum(ref_arr, 0.01))

    # Merge out-of-fold baseline units
    agg = agg.merge(
        baseline_ret_sku_wk[["retailer", "sku", "week", "baseline_units"]],
        on=["retailer", "sku", "week"],
        how="inner",
    )
    agg["y_log_lift"] = np.log(agg["actual_units"] + 1.0) - np.log(agg["baseline_units"] + 1.0)
    agg["intercept"] = 1.0

    return agg, comp_ref_price


def _bayes_linear_update(
    X: np.ndarray,
    y: np.ndarray,
    prior_mean: np.ndarray,
    prior_var: np.ndarray,
    sigma2: float,
) -> PosteriorParams:
    """Closed-form conjugate Gaussian linear regression posterior."""
    Lambda_0 = np.diag(1.0 / np.maximum(prior_var, 1e-6))
    if X.shape[0] == 0:
        return PosteriorParams(mean=prior_mean.copy(), cov=np.linalg.inv(Lambda_0))
    precision = Lambda_0 + (1.0 / sigma2) * (X.T @ X)
    cov = np.linalg.inv(precision)
    rhs = Lambda_0 @ prior_mean + (1.0 / sigma2) * (X.T @ y)
    mean = cov @ rhs
    return PosteriorParams(mean=mean, cov=cov)


def fit_hierarchical_uplift(
    uplift_df: pd.DataFrame,
    products_df: pd.DataFrame,
    comp_ref_price: Dict[Tuple[str, str], float],
) -> UpliftModel:
    """Fit 3-level empirical Bayes log-log uplift model (Global -> Category -> SKU×Retailer)."""
    p = len(FEATURE_NAMES)
    X_all = uplift_df[FEATURE_NAMES].to_numpy(dtype=float)
    y_all = uplift_df["y_log_lift"].to_numpy(dtype=float)
    sku_to_cat = products_df.set_index("sku")["category"].to_dict()

    # Level 1: Global ridge estimate
    ridge = np.eye(p) * 1.0
    ridge[IDX["intercept"], IDX["intercept"]] = 0.05
    global_mean = np.linalg.solve(X_all.T @ X_all + ridge, X_all.T @ y_all)
    global_resid = y_all - X_all @ global_mean
    sigma2 = max(0.005, float(np.var(global_resid)))

    # Weakly informative prior variance for global -> category pooling
    tau_cat = np.array([
        0.15,   # intercept
        0.60,   # own elasticity
        0.15,   # display
        0.15,   # feature
        0.12,   # bundle
        0.12,   # bogo
        0.25,   # cross price
        0.15,   # lead1
        0.20,   # lag1 dip
        0.15,   # lag2 dip
        0.25,   # comp
    ], dtype=float)
    prior_var_cat = tau_cat ** 2

    # Level 2: Category posteriors centered at global_mean
    cat_posteriors: Dict[str, PosteriorParams] = {}
    for cat, grp in uplift_df.groupby("category"):
        Xc = grp[FEATURE_NAMES].to_numpy(dtype=float)
        yc = grp["y_log_lift"].to_numpy(dtype=float)
        cat_posteriors[str(cat)] = _bayes_linear_update(Xc, yc, global_mean, prior_var_cat, sigma2)

    # Empirical Bayes moment estimate for category -> SKU×retailer prior std on own elasticity
    base_tau_sku = np.array([
        0.10,   # intercept
        0.45,   # own elasticity (refined below via EB moment check)
        0.08,   # display
        0.08,   # feature
        0.06,   # bundle
        0.06,   # bogo
        0.12,   # cross price
        0.06,   # lead1
        0.10,   # lag1 dip
        0.08,   # lag2 dip
        0.12,   # comp
    ], dtype=float)

    raw_own_ests, raw_own_vars, cat_own_means = [], [], []
    for (ret, sku), grp in uplift_df.groupby(["retailer", "sku"]):
        cat = str(grp["category"].iloc[0])
        if (grp["log_price_ratio"] < -1e-4).sum() >= 3:
            Xg = grp[FEATURE_NAMES].to_numpy(dtype=float)
            yg = grp["y_log_lift"].to_numpy(dtype=float)
            weak_var = np.full(p, 1.0)
            p_raw = _bayes_linear_update(Xg, yg, cat_posteriors[cat].mean, weak_var, sigma2)
            raw_own_ests.append(float(p_raw.mean[IDX["log_price_ratio"]]))
            raw_own_vars.append(float(p_raw.cov[IDX["log_price_ratio"], IDX["log_price_ratio"]]))
            cat_own_means.append(float(cat_posteriors[cat].mean[IDX["log_price_ratio"]]))

    if len(raw_own_ests) >= 5:
        diffs_sq = (np.array(raw_own_ests) - np.array(cat_own_means)) ** 2
        eb_var = float(np.mean(diffs_sq) - np.mean(raw_own_vars))
        base_tau_sku[IDX["log_price_ratio"]] = float(np.clip(math.sqrt(max(eb_var, 0.04)), 0.15, 0.90))

    prior_var_sku = base_tau_sku ** 2

    # Level 3: (Retailer, SKU) posteriors centered at category mean
    sku_ret_posteriors: Dict[Tuple[str, str], PosteriorParams] = {}
    n_obs: Dict[Tuple[str, str], int] = {}
    n_promo: Dict[Tuple[str, str], int] = {}
    resids: List[np.ndarray] = []

    for (ret, sku), grp in uplift_df.groupby(["retailer", "sku"]):
        key = (str(ret), str(sku))
        cat = str(grp["category"].iloc[0])
        Xg = grp[FEATURE_NAMES].to_numpy(dtype=float)
        yg = grp["y_log_lift"].to_numpy(dtype=float)
        post = _bayes_linear_update(Xg, yg, cat_posteriors[cat].mean, prior_var_sku, sigma2)
        sku_ret_posteriors[key] = post
        n_obs[key] = int(len(grp))
        n_promo[key] = int((grp["log_price_ratio"] < -1e-4).sum())
        resids.append(yg - Xg @ post.mean)

    residual_pool = np.concatenate(resids) if resids else np.array([0.0])
    # Refit residual sigma from pooled SKU-level residuals (more accurate than global)
    sigma_resid = float(max(0.05, np.std(residual_pool)))

    return UpliftModel(
        global_mean=global_mean,
        category_posteriors=cat_posteriors,
        sku_retailer_posteriors=sku_ret_posteriors,
        sku_to_category=sku_to_cat,
        sigma_resid=sigma_resid,
        tau_sku=base_tau_sku,
        n_obs_by_key=n_obs,
        n_promo_obs_by_key=n_promo,
        comp_ref_price=comp_ref_price,
        residual_pool=residual_pool,
    )
