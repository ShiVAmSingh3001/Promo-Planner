"""Phase 8 tests: snapshot forecast cache, shadow mode write-back block, audit model_version, gate scenarios.

Runs 100% offline. Hard rule: tests/ NEVER reads data/ground_truth/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.agents.approval import compute_plan_hash, execute_idempotent_writeback, issue_approval_token
from backend.agents.state import AgentSQLiteStore
from backend.ml.uplift import FEATURE_NAMES, PosteriorParams, UpliftModel
from backend.opt.model_cache import (
    MODEL_VERSION,
    compute_snapshot_cache_key,
    load_forecast_cache,
    save_forecast_cache,
)
from eval.gate import build_50_scenarios


def test_snapshot_cache_roundtrip_without_pickle(tmp_path):
    p = len(FEATURE_NAMES)
    mean = np.linspace(-2.0, 0.5, p)
    cov = np.eye(p) * 0.02
    uplift = UpliftModel(
        global_mean=mean,
        category_posteriors={"chips": PosteriorParams(mean=mean, cov=cov)},
        sku_retailer_posteriors={("RET-A", "SKU-001"): PosteriorParams(mean=mean, cov=cov)},
        sku_to_category={"SKU-001": "chips"},
        sigma_resid=0.09,
        tau_sku=np.full(p, 0.1),
        n_obs_by_key={("RET-A", "SKU-001"): 80},
        n_promo_obs_by_key={("RET-A", "SKU-001"): 12},
        comp_ref_price={("RET-A", "SKU-001"): 50.0},
        residual_pool=np.array([-0.03, 0.0, 0.04]),
    )
    base_df = pd.DataFrame(
        [{"retailer": "RET-A", "sku": "SKU-001", "week": 195, "baseline_units": 1234.5}]
    )
    key = compute_snapshot_cache_key("snap-1", 195, 13, 42, MODEL_VERSION)
    assert load_forecast_cache(tmp_path, key) is None
    save_forecast_cache(tmp_path, key, base_df, uplift)

    loaded = load_forecast_cache(tmp_path, key)
    assert loaded is not None
    l_base, l_uplift = loaded
    assert float(l_base.iloc[0]["baseline_units"]) == 1234.5
    assert np.allclose(l_uplift.global_mean, uplift.global_mean)
    assert np.allclose(l_uplift.sku_retailer_posteriors[("RET-A", "SKU-001")].cov, cov)
    assert l_uplift.sigma_resid == 0.09
    assert l_uplift.n_promo_obs_by_key[("RET-A", "SKU-001")] == 12


def test_shadow_mode_blocks_writeback(tmp_path):
    store = AgentSQLiteStore(tmp_path / "shadow.db")
    plans = {
        "RET-A": {
            "selected_events": [
                {
                    "event_id": "E1",
                    "retailer": "RET-A",
                    "sku": "SKU-001",
                    "substitute_group": "SG-01",
                    "week_in_quarter": 6,
                    "mechanic": "price_off",
                    "depth": 0.10,
                    "display": 0,
                    "feature": 0,
                    "regular_price": 50.0,
                    "wholesale_price": 37.0,
                    "unit_cost": 22.0,
                    "funding_share": 0.70,
                    "fees_inr": 0.0,
                    "baseline_units": 1000.0,
                    "promo_units": 1300.0,
                    "dip_units": 50.0,
                    "cannibalization_margin_lost": 0.0,
                }
            ],
            "open_violations": [],
        }
    }
    ph = compute_plan_hash(plans)
    tok = issue_approval_token(ph, approver="mgr_test", role="manager", open_violations=[])
    res = execute_idempotent_writeback(
        retailer_plans=plans,
        open_violations=[],
        approval_token=tok,
        store=store,
        shadow_mode=True,
    )
    assert res["status"] == "BLOCKED_SHADOW_MODE"
    assert store.count_writebacks() == 0


def test_gate_builds_50_varied_scenarios():
    scenarios = build_50_scenarios()
    assert len(scenarios) == 50
    ids = {s["id"] for s in scenarios}
    assert len(ids) == 50
    assert any(s["spec"].prioritize_new_flavors for s in scenarios)
    assert any(s["spec"].avoid_competitor_promo_weeks for s in scenarios)
    assert any(s["spec"].depth_cap == 0.15 for s in scenarios)


def test_api_respects_shadow_mode_env(monkeypatch):
    from backend.api.main import app

    monkeypatch.setenv("SHADOW_MODE", "true")
    c = TestClient(app)
    r = c.get("/api/health")
    assert r.status_code == 200
    assert r.json()["shadow_mode"] is True
