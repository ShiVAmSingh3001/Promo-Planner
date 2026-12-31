"""Phase 2 tests: decision maths, independent constraint checker, and rules baseline.

Hard rule: tests/ NEVER reads data/ground_truth/.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.core.constraints import (
    PlannedEvent,
    check_plan,
)
from backend.core.money import (
    compute_event_economics,
    compute_event_economics_from_prices,
    retailer_promo_margin,
)
from backend.core.schemas import ContractTerms
from backend.opt.rules_baseline import run_rules_baseline


def _contract(**overrides) -> ContractTerms:
    base = dict(
        retailer_id="RET-A",
        retailer_name="FreshMart",
        effective_quarter="Q1-2027",
        quarterly_budget_inr=100_000.0,
        slot_limit_per_week=2,
        margin_floor=0.18,
        funding_share=0.70,
        allowed_depths=[0.10, 0.15, 0.20],
        display_fee_inr=4_500.0,
        feature_fee_inr=3_000.0,
        blackout_weeks_in_quarter=[1, 13],
        max_events_per_sku_quarter=2,
        min_gap_weeks=3,
        verified=True,
    )
    base.update(overrides)
    return ContractTerms(**base)


def _event(event_id: str = "E1", **overrides) -> PlannedEvent:
    base = dict(
        event_id=event_id,
        retailer="RET-A",
        sku="SKU-001",
        substitute_group="SG-01",
        week_in_quarter=4,
        mechanic="price_off",
        depth=0.20,
        display=0,
        feature=0,
        regular_price=100.0,
        wholesale_price=74.0,
        unit_cost=45.0,
        funding_share=0.70,
        fees_inr=0.0,
        baseline_units=1000.0,
        promo_units=1500.0,
        dip_units=100.0,
        cannibalization_margin_lost=0.0,
    )
    base.update(overrides)
    return PlannedEvent(**base)


# ---------------------------------------------------------------------------
# Decision maths (core/money.py)
# ---------------------------------------------------------------------------

def test_worked_example_net_minus_100():
    """SPEC section 5 worked example: m=8, f=2, b=1000, u=1600, fees=500, dip=150 -> net=-100."""
    econ = compute_event_economics(
        unit_margin=8.0,
        funding_per_unit=2.0,
        baseline_units=1000.0,
        promo_units=1600.0,
        fees=500.0,
        dip_units=150.0,
        cannibalization_margin_lost=0.0,
    )
    assert econ.incremental_volume == pytest.approx(600.0)
    assert econ.incremental_gross_profit == pytest.approx(3600.0)
    assert econ.promo_cost == pytest.approx(3700.0)
    assert econ.net_profit == pytest.approx(-100.0)
    assert econ.roi == pytest.approx(-100.0 / 3700.0)
    # Trade spend (cash budget) = u * f + fees = 1600 * 2 + 500 = 3700
    assert econ.trade_spend == pytest.approx(3700.0)


def test_money_from_prices_with_cannibalization():
    # P=100, W=70, C=50 -> m=20; d=0.20, s=0.50 -> f=10
    econ = compute_event_economics_from_prices(
        regular_price=100.0,
        wholesale_price=70.0,
        unit_cost=50.0,
        depth=0.20,
        funding_share=0.50,
        baseline_units=500.0,
        promo_units=900.0,
        fees=1000.0,
        dip_units=50.0,
        cannibalization_margin_lost=400.0,
    )
    # IGP = (900-500)*(20-10) - 400 = 4000 - 400 = 3600
    # promo_cost = 500*10 + 1000 + 50*20 = 7000
    # net = -3400; trade_spend = 900*10 + 1000 = 10000
    assert econ.unit_margin == pytest.approx(20.0)
    assert econ.funding_per_unit == pytest.approx(10.0)
    assert econ.incremental_gross_profit == pytest.approx(3600.0)
    assert econ.promo_cost == pytest.approx(7000.0)
    assert econ.net_profit == pytest.approx(-3400.0)
    assert econ.trade_spend == pytest.approx(10000.0)
    assert econ.roi == pytest.approx(-3400.0 / 7000.0)


def test_roi_is_none_when_promo_cost_non_positive():
    econ = compute_event_economics(
        unit_margin=10.0,
        funding_per_unit=0.0,
        baseline_units=100.0,
        promo_units=120.0,
        fees=0.0,
        dip_units=0.0,
    )
    assert econ.promo_cost == 0.0
    assert econ.roi is None


def test_retailer_promo_margin_formula():
    # P=100, W=74, d=0.20, s=0.70 -> f=14, promo shelf=80, net cost=60 -> margin=20/80=0.25
    assert retailer_promo_margin(100.0, 74.0, 0.20, 0.70) == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Independence check (Hard rule 3)
# ---------------------------------------------------------------------------

def test_constraints_never_imports_optimizer():
    src = Path("backend/core/constraints.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "opt" not in alias.name.split(".")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "opt" not in mod.split(".")


# ---------------------------------------------------------------------------
# Constraints: one passing and one failing test for EVERY rule
# ---------------------------------------------------------------------------

def test_budget_pass_and_fail():
    c = _contract(quarterly_budget_inr=25_000.0)
    # u=1500, f=0.7*0.2*100=14 -> trade_spend=21,000 <= 25,000
    assert check_plan([_event("E1", promo_units=1500.0)], {"RET-A": c}) == []
    # u=2000 -> trade_spend=28,000 > 25,000
    viols = check_plan([_event("E1", promo_units=2000.0)], {"RET-A": c})
    assert [v.rule_id for v in viols] == ["BUDGET_EXCEEDED"]


def test_slot_limit_pass_and_fail():
    c = _contract(slot_limit_per_week=2)
    ok_plan = [
        _event("E1", sku="SKU-001", substitute_group="SG-01", week_in_quarter=4),
        _event("E2", sku="SKU-002", substitute_group="SG-02", week_in_quarter=4),
    ]
    assert check_plan(ok_plan, {"RET-A": c}) == []

    bad_plan = ok_plan + [
        _event("E3", sku="SKU-003", substitute_group="SG-03", week_in_quarter=4),
    ]
    viols = check_plan(bad_plan, {"RET-A": c})
    assert [v.rule_id for v in viols] == ["SLOT_LIMIT_EXCEEDED"]
    assert set(viols[0].event_ids) == {"E1", "E2", "E3"}


def test_max_events_per_sku_pass_and_fail():
    c = _contract(max_events_per_sku_quarter=2, min_gap_weeks=3)
    ok_plan = [
        _event("E1", week_in_quarter=3),
        _event("E2", week_in_quarter=7),
    ]
    assert check_plan(ok_plan, {"RET-A": c}) == []

    bad_plan = ok_plan + [_event("E3", week_in_quarter=11)]
    viols = check_plan(bad_plan, {"RET-A": c})
    assert [v.rule_id for v in viols] == ["MAX_EVENTS_PER_SKU"]


def test_min_gap_pass_and_fail():
    c = _contract(min_gap_weeks=3)
    ok_plan = [
        _event("E1", week_in_quarter=4),
        _event("E2", week_in_quarter=7),  # gap = 3
    ]
    assert check_plan(ok_plan, {"RET-A": c}) == []

    bad_plan = [
        _event("E1", week_in_quarter=4),
        _event("E2", week_in_quarter=6),  # gap = 2 < 3
    ]
    viols = check_plan(bad_plan, {"RET-A": c})
    assert [v.rule_id for v in viols] == ["MIN_GAP_VIOLATION"]


def test_allowed_depth_band_pass_and_fail():
    c = _contract(allowed_depths=[0.10, 0.15, 0.20])
    assert check_plan([_event("E1", depth=0.15)], {"RET-A": c}) == []

    viols = check_plan([_event("E1", depth=0.25)], {"RET-A": c})
    assert [v.rule_id for v in viols] == ["DEPTH_BAND_INVALID"]


def test_margin_floor_pass_and_fail():
    c = _contract(margin_floor=0.18, allowed_depths=[0.20, 0.30])
    # d=0.20, s=0.70, P=100, W=74 -> retailer margin = 0.25 >= 0.18
    assert check_plan([_event("E1", depth=0.20, funding_share=0.70)], {"RET-A": c}) == []
    # d=0.30, s=0.30, P=100, W=74 -> shelf=70, net W=74-9=65 -> margin=5/70=7.1% < 18%
    viols = check_plan([_event("E1", depth=0.30, funding_share=0.30)], {"RET-A": c})
    assert [v.rule_id for v in viols] == ["MARGIN_FLOOR_VIOLATION"]


def test_substitute_overlap_pass_and_fail():
    c = _contract(slot_limit_per_week=3)
    ok_plan = [
        _event("E1", sku="SKU-001", substitute_group="SG-01", week_in_quarter=4),
        _event("E2", sku="SKU-002", substitute_group="SG-01", week_in_quarter=5),
    ]
    assert check_plan(ok_plan, {"RET-A": c}) == []

    bad_plan = [
        _event("E1", sku="SKU-001", substitute_group="SG-01", week_in_quarter=4),
        _event("E2", sku="SKU-002", substitute_group="SG-01", week_in_quarter=4),
    ]
    viols = check_plan(bad_plan, {"RET-A": c})
    assert [v.rule_id for v in viols] == ["SUBSTITUTE_OVERLAP"]


def test_blackout_week_pass_and_fail():
    c = _contract(blackout_weeks_in_quarter=[1, 13])
    assert check_plan([_event("E1", week_in_quarter=2)], {"RET-A": c}) == []

    viols = check_plan([_event("E1", week_in_quarter=13)], {"RET-A": c})
    assert [v.rule_id for v in viols] == ["BLACKOUT_WEEK_VIOLATION"]


def test_unverified_contract_and_duplicate_sku_week():
    unverified = _contract(verified=False)
    viols_u = check_plan([_event("E1")], {"RET-A": unverified}, require_verified=True)
    assert [v.rule_id for v in viols_u] == ["UNVERIFIED_CONTRACT"]

    c = _contract(verified=True, slot_limit_per_week=5, min_gap_weeks=1, max_events_per_sku_quarter=3)
    dup_plan = [
        _event("E1", sku="SKU-001", substitute_group="SG-01", week_in_quarter=4),
        _event("E2", sku="SKU-001", substitute_group="SG-01", week_in_quarter=4),
    ]
    viols_d = check_plan(dup_plan, {"RET-A": c})
    assert "DUPLICATE_SKU_WEEK" in [v.rule_id for v in viols_d]


# ---------------------------------------------------------------------------
# Rules baseline integration test (uses observable data only)
# ---------------------------------------------------------------------------

def test_rules_baseline_produces_valid_plan():
    res = run_rules_baseline("config.yaml")
    assert res.n_last_year_events > 0
    assert res.n_accepted + res.n_rejected_neg_roi + res.n_rejected_constraint == res.n_last_year_events
    assert res.violations == []
    assert 0.0 <= res.share_accepted <= 1.0
    assert res.share_rejected_neg_roi + res.share_rejected_constraint + res.share_accepted == pytest.approx(1.0, abs=2e-4)
