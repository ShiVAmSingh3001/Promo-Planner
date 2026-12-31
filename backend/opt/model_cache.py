"""Disk cache for fitted baseline + uplift forecast scores per data snapshot.

Mirrors the case study's weekly batch scoring architecture: fitting LightGBM +
hierarchical Bayesian uplift once per data snapshot avoids repeating ~60-90s of
training on every planner scenario run. Uses pure JSON + CSV + NumPy (no pickle).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from backend.ml.uplift import PosteriorParams, UpliftModel


MODEL_VERSION = "lgbm-poisson+eb-loglog-v1"


def compute_snapshot_cache_key(
    data_snapshot_id: str,
    origin_week: int,
    horizon_weeks: int,
    seed: int,
    model_version: str = MODEL_VERSION,
) -> str:
    raw = f"{data_snapshot_id}|o={origin_week}|h={horizon_weeks}|s={seed}|m={model_version}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def save_forecast_cache(
    cache_dir: str | Path,
    cache_key: str,
    target_baseline: pd.DataFrame,
    uplift_model: UpliftModel,
    metadata: Optional[Dict[str, object]] = None,
) -> Path:
    """Persist baseline forecast dataframe and UpliftModel cleanly without pickle."""
    slot = Path(cache_dir) / cache_key
    slot.mkdir(parents=True, exist_ok=True)
    target_baseline.to_csv(slot / "baseline.csv", index=False)

    arrays: Dict[str, np.ndarray] = {
        "global_mean": uplift_model.global_mean,
        "tau_sku": uplift_model.tau_sku,
        "residual_pool": uplift_model.residual_pool,
    }
    cat_keys = sorted(uplift_model.category_posteriors.keys())
    for i, ck in enumerate(cat_keys):
        post = uplift_model.category_posteriors[ck]
        arrays[f"cat_mean_{i}"] = post.mean
        arrays[f"cat_cov_{i}"] = post.cov

    sr_keys = sorted(uplift_model.sku_retailer_posteriors.keys())
    for i, sk in enumerate(sr_keys):
        post = uplift_model.sku_retailer_posteriors[sk]
        arrays[f"sr_mean_{i}"] = post.mean
        arrays[f"sr_cov_{i}"] = post.cov

    np.savez(slot / "uplift_arrays.npz", **arrays)

    meta = {
        "cache_key": cache_key,
        "model_version": MODEL_VERSION,
        "cat_keys": cat_keys,
        "sr_keys": [list(k) for k in sr_keys],
        "sku_to_category": uplift_model.sku_to_category,
        "sigma_resid": float(uplift_model.sigma_resid),
        "n_obs_by_key": {f"{k[0]}|{k[1]}": int(v) for k, v in uplift_model.n_obs_by_key.items()},
        "n_promo_obs_by_key": {f"{k[0]}|{k[1]}": int(v) for k, v in uplift_model.n_promo_obs_by_key.items()},
        "comp_ref_price": {f"{k[0]}|{k[1]}": float(v) for k, v in uplift_model.comp_ref_price.items()},
        "extra": metadata or {},
    }
    (slot / "uplift_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return slot


def load_forecast_cache(
    cache_dir: str | Path,
    cache_key: str,
) -> Optional[Tuple[pd.DataFrame, UpliftModel]]:
    """Load cached (target_baseline, uplift_model), or return None on miss."""
    slot = Path(cache_dir) / cache_key
    base_p = slot / "baseline.csv"
    meta_p = slot / "uplift_meta.json"
    arr_p = slot / "uplift_arrays.npz"
    if not (base_p.exists() and meta_p.exists() and arr_p.exists()):
        return None

    target_baseline = pd.read_csv(base_p)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    npz = np.load(arr_p, allow_pickle=False)

    cat_post: Dict[str, PosteriorParams] = {}
    for i, ck in enumerate(meta["cat_keys"]):
        cat_post[str(ck)] = PosteriorParams(mean=npz[f"cat_mean_{i}"], cov=npz[f"cat_cov_{i}"])

    sr_post: Dict[Tuple[str, str], PosteriorParams] = {}
    for i, pair in enumerate(meta["sr_keys"]):
        sr_post[(str(pair[0]), str(pair[1]))] = PosteriorParams(
            mean=npz[f"sr_mean_{i}"], cov=npz[f"sr_cov_{i}"]
        )

    def _split_map(d: Dict[str, object], cast_fn):
        out = {}
        for k, v in d.items():
            a, b = k.split("|", 1)
            out[(a, b)] = cast_fn(v)
        return out

    uplift = UpliftModel(
        global_mean=npz["global_mean"],
        category_posteriors=cat_post,
        sku_retailer_posteriors=sr_post,
        sku_to_category={str(k): str(v) for k, v in meta["sku_to_category"].items()},
        sigma_resid=float(meta["sigma_resid"]),
        tau_sku=npz["tau_sku"],
        n_obs_by_key=_split_map(meta["n_obs_by_key"], int),
        n_promo_obs_by_key=_split_map(meta["n_promo_obs_by_key"], int),
        comp_ref_price=_split_map(meta["comp_ref_price"], float),
        residual_pool=npz["residual_pool"],
    )
    return target_baseline, uplift
