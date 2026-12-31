"""Phase 4 tests: candidate pre-filter, cannibalization, MIP solver, check loop, inject_fault.

Hard rule: tests/ NEVER reads data/ground_truth/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.core.constraints import check_plan
from backend.core.schemas import ContractTerms
from backend.ml.intervals import EventForecastIntervals, IntervalSummary
from backend.opt.candidates import ScoredCandidate, build_scored_candidates
from backend.opt.solver import solve_retailer_plan


def _dummy_iv(mean_u: float, mean_net: float, std_net: float) -> EventForecastIntervals:
    u_s = IntervalSummary(p10=mean_u * 0.9, p50=mean_u, p90=mean_u * 1.1, mean=mean_u, std=mean_u * 0.05)
    n_s = IntervalSummary(p10=mean_net - std_net, p50=mean_net, p90=mean_net + std_net, mean=mean_net, std=std_net)
    r_s = IntervalSummary(p10=-0.1, p50=0.2, p90=0.5, mean=0.2, std=0.1)
    return EventForecastIntervals(units=u_s, incremental_gross_profit=n_s, net_profit=n_s, roi=r_s)


def _cand(
    cid: str,
    sku: str,
    sg: str,
    wk: int,
    depth: float = 0.15,
    net: float = 5000.0,
    std: float = 500.0,
    spend: float = 10000.0,
    dip_units: float = 20.0,
    ret: str = "RET-A",
) -> ScoredCandidate:
    # Set promo_units_mean so trade_spend() matches `spend` exactly (f = 0.7 * depth * 100)
    f = 0.7 * depth * 100.0
    u = spend / f
    return ScoredCandidate(
        candidate_id=cid,
        retailer=ret,
        sku=sku,
        name=sku,
        category="chips",
        substitute_group=sg,
        week=195 + wk - 1,
        week_in_quarter=wk,
        mechanic="price_off",
        depth=depth,
        display=0,
        feature=0,
        support_label="none",
        regular_price=100.0,
        wholesale_price=74.0,
        unit_cost=45.0,
        funding_share=0.70,
        fees_inr=0.0,
        baseline_units=max(100.0, u * 0.6),
        promo_units_mean=u,
        dip_units=dip_units,
        cannibalization_margin_lost=0.0,
        igp_mean=net + spend * 0.5,
        promo_cost_mean=spend * 0.5,
        net_profit_mean=net,
        net_profit_std=std,
        risk_adjusted_score=net - 0.5 * std,
        trade_spend=spend,
        roi_mean=0.5,
        own_elasticity_std=0.1,
        intervals=_dummy_iv(u, net, std),
    )


def _contract(**overrides) -> ContractTerms:
    base = dict(
        retailer_id="RET-A",
        retailer_name="FreshMart",
        effective_quarter="Y4-Q4",
        quarterly_budget_inr=100_000.0,
        slot_limit_per_week=1,
        margin_floor=0.18,
        funding_share=0.70,
        allowed_depths=[0.10, 0.15, 0.20],
        display_fee_inr=4500.0,
        feature_fee_inr=3000.0,
        blackout_weeks_in_quarter=[1, 13],
        max_events_per_sku_quarter=2,
        min_gap_weeks=3,
        verified=True,
    )
    base.update(overrides)
    return ContractTerms(**base)


def test_solver_produces_valid_optimal_plan():
    c = _contract(slot_limit_per_week=2, quarterly_budget_inr=25_000.0)
    cands = [
        _cand("C1", "SKU-1", "SG-1", 3, net=8000.0, spend=10000.0),
        _cand("C2", "SKU-2", "SG-2", 3, net=7000.0, spend=10000.0),
        _cand("C3", "SKU-3", "SG-3", 3, net=6000.0, spend=10000.0),
        _cand("C4", "SKU-1", "SG-1", 4, net=5000.0, spend=10000.0),
    ]
    res = solve_retailer_plan("RET-A", cands, c)
    assert res.status == "OPTIMAL"
    assert res.open_violations == []
    assert check_plan(res.selected_events, {"RET-A": c}) == []
    assert res.trade_spend_inr <= 25_000.0 + 1e-6
    assert {e.event_id for e in res.selected_events} == {"C1", "C2"}


def test_inject_fault_slot_limit_caught_and_fixed():
    c = _contract(slot_limit_per_week=1, quarterly_budget_inr=100_000.0)
    cands = [
        _cand("C1", "SKU-1", "SG-1", 4, net=8000.0, spend=10000.0),
        _cand("C2", "SKU-2", "SG-2", 4, net=7500.0, spend=10000.0),
        _cand("C3", "SKU-3", "SG-3", 4, net=7000.0, spend=10000.0),
    ]
    res = solve_retailer_plan("RET-A", cands, c, max_check_rounds=3, inject_fault="slot_limit")
    assert res.rounds_used == 2
    assert any(v.rule_id == "SLOT_LIMIT_EXCEEDED" for v in res.round_history[0].violations)
    assert "added_rule:slot_limit" in res.round_history[0].constraints_added
    assert res.open_violations == []
    assert len(res.selected_events) == 1
    assert res.selected_events[0].event_id == "C1"


def test_inject_fault_substitute_overlap_caught_and_fixed():
    c = _contract(slot_limit_per_week=3, quarterly_budget_inr=100_000.0)
    cands = [
        _cand("C1", "SKU-1", "SG-1", 5, net=9000.0, spend=10000.0),
        _cand("C2", "SKU-2", "SG-1", 5, net=8500.0, spend=10000.0),
    ]
    res = solve_retailer_plan("RET-A", cands, c, max_check_rounds=3, inject_fault="substitute_overlap")
    assert res.rounds_used == 2
    assert any(v.rule_id == "SUBSTITUTE_OVERLAP" for v in res.round_history[0].violations)
    assert res.open_violations == []
    assert len(res.selected_events) == 1


def test_inject_fault_budget_caught_and_fixed():
    c = _contract(slot_limit_per_week=3, quarterly_budget_inr=15_000.0)
    cands = [
        _cand("C1", "SKU-1", "SG-1", 4, net=9000.0, spend=10000.0),
        _cand("C2", "SKU-2", "SG-2", 4, net=8000.0, spend=10000.0),
    ]
    res = solve_retailer_plan("RET-A", cands, c, max_check_rounds=3, inject_fault="budget")
    assert res.rounds_used == 2
    assert any(v.rule_id == "BUDGET_EXCEEDED" for v in res.round_history[0].violations)
    assert res.open_violations == []
    assert res.trade_spend_inr <= 15_000.0 + 1e-6


def test_additivity_check_flags_overlapping_dip():
    c = _contract(slot_limit_per_week=2, min_gap_weeks=2, quarterly_budget_inr=100_000.0)
    cands = [
        _cand("C1", "SKU-1", "SG-1", 3, net=9000.0, spend=10000.0, dip_units=100.0),
        _cand("C2", "SKU-1", "SG-1", 5, net=9000.0, spend=10000.0, dip_units=100.0),  # gap=2 < 3
    ]
    res = solve_retailer_plan("RET-A", cands, c)
    assert res.open_violations == []
    assert res.additivity_check.n_overlapping_dip_pairs == 1
    assert res.additivity_check.joint_simulated_net_profit_inr < res.additivity_check.summed_event_net_profit_inr


def test_tiny_budget_returns_valid_empty_plan():
    c = _contract(quarterly_budget_inr=100.0)
    cands = [_cand("C1", "SKU-1", "SG-1", 4, net=9000.0, spend=10000.0)]
    res = solve_retailer_plan("RET-A", cands, c)
    assert res.open_violations == []
    assert len(res.selected_events) == 0


def test_prefilter_and_cannibalization_in_candidates():
    """Verify blackout/margin pre-filtering and non-zero cannibalization on sister SKUs."""
    from backend.ml.uplift import FEATURE_NAMES, IDX, PosteriorParams, UpliftModel

    p = len(FEATURE_NAMES)
    mean = np.zeros(p)
    mean[IDX["log_price_ratio"]] = -2.2
    mean[IDX["display"]] = 0.22
    mean[IDX["feature"]] = 0.15
    mean[IDX["sister_log_price_ratio"]] = 0.40
    mean[IDX["lag1_discount_log"]] = -0.50
    mean[IDX["lag2_discount_log"]] = -0.20
    cov = np.eye(p) * 0.01

    model = UpliftModel(
        global_mean=mean,
        category_posteriors={"chips": PosteriorParams(mean=mean, cov=cov)},
        sku_retailer_posteriors={
            ("RET-A", "SKU-1"): PosteriorParams(mean=mean, cov=cov),
            ("RET-A", "SKU-2"): PosteriorParams(mean=mean, cov=cov),
        },
        sku_to_category={"SKU-1": "chips", "SKU-2": "chips"},
        sigma_resid=0.08,
        tau_sku=np.full(p, 0.1),
        n_obs_by_key={("RET-A", "SKU-1"): 100, ("RET-A", "SKU-2"): 100},
        n_promo_obs_by_key={("RET-A", "SKU-1"): 15, ("RET-A", "SKU-2"): 15},
        comp_ref_price={},
        residual_pool=np.array([0.0, 0.02, -0.02]),
    )
    products = pd.DataFrame(
        {
            "sku": ["SKU-1", "SKU-2"],
            "name": ["A", "B"],
            "category": ["chips", "chips"],
            "substitute_group": ["SG-1", "SG-1"],
            "regular_price": [100.0, 100.0],
            "wholesale_price": [74.0, 74.0],
            "unit_cost": [45.0, 45.0],
        }
    )
    rows = []
    for sku in ("SKU-1", "SKU-2"):
        for wk in range(195, 208):
            rows.append({"retailer": "RET-A", "sku": sku, "week": wk, "baseline_units": 1000.0})
    baseline_df = pd.DataFrame(rows)
    c = _contract(allowed_depths=[0.10, 0.20, 0.30], funding_share=0.50, margin_floor=0.18, blackout_weeks_in_quarter=[1, 13])

    cands, counts = build_scored_candidates(
        retailer_id="RET-A",
        contract=c,
        products_df=products,
        target_baseline=baseline_df,
        uplift_model=model,
        origin_week=195,
        n_mc_draws=40,
        seed=42,
    )
    assert counts["filtered_blackout"] > 0
    assert counts["filtered_margin_floor"] > 0  # d=0.30 at s=0.50 violates 18% margin floor
    assert all(ev.week_in_quarter not in (1, 13) for ev in cands)
    assert all(ev.cannibalization_margin_lost > 0.0 for ev in cands)


def test_priority_bonus_never_adds_loss_making_event():
    """New-flavour bonus must ONLY favour events with base score (mean - lambda*std) > 0."""
    from backend.ml.uplift import FEATURE_NAMES, IDX, PosteriorParams, UpliftModel

    p = len(FEATURE_NAMES)
    mean_loss = np.zeros(p)
    mean_loss[IDX["log_price_ratio"]] = -0.3  # weak elasticity -> deeply loss-making
    mean_gain = np.zeros(p)
    mean_gain[IDX["log_price_ratio"]] = -3.8  # strong elasticity -> profitable
    cov = np.eye(p) * 0.001

    model = UpliftModel(
        global_mean=mean_gain,
        category_posteriors={"chips": PosteriorParams(mean=mean_gain, cov=cov)},
        sku_retailer_posteriors={
            ("RET-A", "SKU-LOSS"): PosteriorParams(mean=mean_loss, cov=cov),
            ("RET-A", "SKU-GAIN"): PosteriorParams(mean=mean_gain, cov=cov),
        },
        sku_to_category={"SKU-LOSS": "chips", "SKU-GAIN": "chips"},
        sigma_resid=0.05,
        tau_sku=np.full(p, 0.05),
        n_obs_by_key={("RET-A", "SKU-LOSS"): 100, ("RET-A", "SKU-GAIN"): 100},
        n_promo_obs_by_key={("RET-A", "SKU-LOSS"): 15, ("RET-A", "SKU-GAIN"): 15},
        comp_ref_price={},
        residual_pool=np.array([0.0, 0.01, -0.01]),
    )
    products = pd.DataFrame(
        {
            "sku": ["SKU-LOSS", "SKU-GAIN"],
            "name": ["Lossy New", "Strong New"],
            "category": ["chips", "chips"],
            "substitute_group": ["SG-1", "SG-2"],
            "regular_price": [100.0, 100.0],
            "wholesale_price": [74.0, 74.0],
            "unit_cost": [45.0, 45.0],
        }
    )
    rows = [
        {"retailer": "RET-A", "sku": sku, "week": wk, "baseline_units": 1000.0}
        for sku in ("SKU-LOSS", "SKU-GAIN")
        for wk in range(195, 208)
    ]
    baseline_df = pd.DataFrame(rows)
    c = _contract(
        allowed_depths=[0.10],
        funding_share=0.70,
        margin_floor=0.10,
        slot_limit_per_week=2,
        quarterly_budget_inr=500_000.0,
        blackout_weeks_in_quarter=[1, 13],
    )
    lam = 0.5
    bonus = 5000.0
    cands, _ = build_scored_candidates(
        retailer_id="RET-A",
        contract=c,
        products_df=products,
        target_baseline=baseline_df,
        uplift_model=model,
        origin_week=195,
        risk_aversion_lambda=lam,
        priority_skus=["SKU-LOSS", "SKU-GAIN"],
        priority_bonus_inr=bonus,
        n_mc_draws=40,
        seed=42,
    )
    loss_cands = [x for x in cands if x.sku == "SKU-LOSS"]
    gain_cands = [x for x in cands if x.sku == "SKU-GAIN"]
    assert loss_cands and gain_cands
    assert all(x.risk_adjusted_score <= 0.0 for x in loss_cands)
    for x in loss_cands:
        base_s = x.intervals.net_profit.mean - lam * x.intervals.net_profit.std
        assert base_s <= 0.0
        assert x.risk_adjusted_score == pytest.approx(base_s, abs=0.05)
    for x in gain_cands:
        base_s = x.intervals.net_profit.mean - lam * x.intervals.net_profit.std
        if base_s > 0.0:
            assert x.risk_adjusted_score == pytest.approx(base_s + bonus, abs=0.05)

    res = solve_retailer_plan("RET-A", cands, c)
    assert res.open_violations == []
    assert all(e.sku != "SKU-LOSS" for e in res.selected_events)
    assert any(e.sku == "SKU-GAIN" for e in res.selected_events)


def test_candidate_seed_is_deterministic_across_hash_seeds():
    """Two separate Python processes with different PYTHONHASHSEED must score identically."""
    import json
    import os
    import subprocess
    import sys

    code = """
import json, numpy as np, pandas as pd
from backend.core.schemas import ContractTerms
from backend.ml.uplift import FEATURE_NAMES, IDX, PosteriorParams, UpliftModel
from backend.opt.candidates import build_scored_candidates

p = len(FEATURE_NAMES)
mean = np.zeros(p)
mean[IDX["log_price_ratio"]] = -2.4
cov = np.eye(p) * 0.01
model = UpliftModel(
    global_mean=mean,
    category_posteriors={"chips": PosteriorParams(mean=mean, cov=cov)},
    sku_retailer_posteriors={("RET-A", "SKU-1"): PosteriorParams(mean=mean, cov=cov)},
    sku_to_category={"SKU-1": "chips"},
    sigma_resid=0.08, tau_sku=np.full(p, 0.1),
    n_obs_by_key={("RET-A", "SKU-1"): 100}, n_promo_obs_by_key={("RET-A", "SKU-1"): 15},
    comp_ref_price={}, residual_pool=np.array([0.0, 0.02, -0.02]),
)
products = pd.DataFrame({"sku": ["SKU-1"], "name": ["A"], "category": ["chips"], "substitute_group": ["SG-1"], "regular_price": [100.0], "wholesale_price": [74.0], "unit_cost": [45.0]})
baseline = pd.DataFrame([{"retailer": "RET-A", "sku": "SKU-1", "week": wk, "baseline_units": 1000.0} for wk in range(195, 208)])
c = ContractTerms(retailer_id="RET-A", retailer_name="A", effective_quarter="Y4-Q4", quarterly_budget_inr=100000.0, slot_limit_per_week=1, margin_floor=0.18, funding_share=0.70, allowed_depths=[0.10, 0.20], display_fee_inr=4500.0, feature_fee_inr=3000.0, blackout_weeks_in_quarter=[1, 13], max_events_per_sku_quarter=2, min_gap_weeks=3, verified=True)
cands, _ = build_scored_candidates("RET-A", c, products, baseline, model, origin_week=195, n_mc_draws=50, seed=42)
print(json.dumps([(x.candidate_id, x.promo_units_mean, x.net_profit_mean, x.risk_adjusted_score) for x in cands]))
"""
    env1 = {**os.environ, "PYTHONHASHSEED": "1"}
    env2 = {**os.environ, "PYTHONHASHSEED": "99999"}
    out1 = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env1, text=True))
    out2 = json.loads(subprocess.check_output([sys.executable, "-c", code], env=env2, text=True))
    assert out1 == out2
