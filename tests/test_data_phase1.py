"""Phase 1 data tests.

Hard rule: tests/ NEVER reads data/ground_truth/.
All ground-truth checks live in eval/check_planted_effects.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pypdf import PdfReader

from backend.core.config import load_config
from backend.data.generator import generate_all, generate_from_config
from backend.data.store import load_table, query_sqlite


@pytest.fixture(scope="session")
def cfg():
    return load_config("config.yaml")


@pytest.fixture(scope="session")
def generated(cfg):
    out = Path(cfg.data.output_dir)
    if not (out / "sales_weekly.csv").exists():
        generate_all("config.yaml")
    return out


def test_row_counts_and_dimensions(cfg, generated):
    products = load_table("products", generated)
    stores = load_table("stores", generated)
    holidays = load_table("holidays", generated)
    sales = load_table("sales_weekly", generated)
    shipments = load_table("shipments", generated)
    events = load_table("events_history", generated)
    planner = load_table("planner_forecast", generated)

    expected_stores = cfg.data.n_retailers * cfg.data.stores_per_retailer
    expected_sales = cfg.data.n_weeks * expected_stores * cfg.data.n_skus
    expected_shipments = cfg.data.n_weeks * cfg.data.n_retailers * cfg.data.n_skus

    assert cfg.data.n_weeks == 208
    assert len(products) == cfg.data.n_skus
    assert len(stores) == expected_stores
    assert len(holidays) == cfg.data.n_weeks
    assert len(sales) == expected_sales
    assert len(shipments) == expected_shipments
    assert len(events) > 0
    assert len(planner) == len(events)
    assert set(planner["event_id"]) == set(events["event_id"])


def test_no_invalid_values_or_ground_truth_leakage(generated):
    sales = load_table("sales_weekly", generated)
    products = load_table("products", generated)
    shipments = load_table("shipments", generated)
    events = load_table("events_history", generated)

    assert (sales["units"] >= 0).all()
    assert (sales["price"] > 0).all()
    assert (sales["price"] <= sales["regular_price"] + 1e-6).all()
    assert (sales["competitor_price"] > 0).all()
    assert (shipments["units"] >= 0).all()
    assert (products["regular_price"] > products["wholesale_price"]).all()
    assert (products["wholesale_price"] > products["unit_cost"]).all()

    # Observable tables must never include ground-truth-only columns
    forbidden = {
        "true_baseline_units",
        "true_own_elasticity",
        "true_dip_units",
        "true_cannib_margin_inr",
    }
    for df in (sales, products, events):
        assert forbidden.isdisjoint(set(df.columns))


def test_holdout_stores_never_promoted(cfg, generated):
    stores = load_table("stores", generated)
    sales = load_table("sales_weekly", generated)

    holdout_stores = set(stores.loc[stores["is_holdout"], "store"].tolist())
    expected_holdout = cfg.data.n_retailers * max(
        1, int(round(cfg.data.stores_per_retailer * cfg.data.holdout_store_fraction))
    )
    assert len(holdout_stores) == expected_holdout

    h_sales = sales[sales["store"].isin(holdout_stores)]
    assert (h_sales["depth"] == 0.0).all()
    assert (h_sales["mechanic"] == "none").all()
    assert (h_sales["display"] == 0).all()
    assert (h_sales["feature"] == 0).all()
    assert np.allclose(h_sales["price"], h_sales["regular_price"])


def test_everyday_margins_above_contract_floors(cfg, generated):
    products = load_table("products", generated)
    everyday_margin = (products["regular_price"] - products["wholesale_price"]) / products["regular_price"]
    max_floor = max(ret.margin_floor for ret in cfg.active_retailers())
    assert float(everyday_margin.min()) > max_floor


def test_shipments_sanity_against_pos(generated):
    sales = load_table("sales_weekly", generated)
    shipments = load_table("shipments", generated)

    pos_wk = (
        sales.groupby(["retailer", "sku", "week"], as_index=False)["units"]
        .sum()
        .rename(columns={"units": "pos_units"})
    )
    pos_wk["next_week_pos"] = (
        pos_wk.sort_values("week")
        .groupby(["retailer", "sku"])["pos_units"]
        .shift(-1)
    )
    merged = shipments.merge(pos_wk, on=["retailer", "sku", "week"]).dropna()
    corr = float(merged["units"].corr(merged["next_week_pos"]))
    ratio = float(merged["units"].sum() / merged["pos_units"].sum())

    assert corr > 0.90
    assert 0.90 <= ratio <= 1.10


def test_sqlite_query_matches_csv(cfg, generated):
    db_path = Path(cfg.data.sqlite_path)
    assert db_path.exists()
    df_sql = query_sqlite("SELECT COUNT(*) AS n FROM sales_weekly", db_path)
    expected = cfg.data.n_weeks * cfg.data.n_retailers * cfg.data.stores_per_retailer * cfg.data.n_skus
    assert int(df_sql.iloc[0]["n"]) == expected


def test_contracts_and_reviews_created(cfg, generated):
    contracts_dir = Path(cfg.data.contracts_dir)
    reviews_dir = Path(cfg.data.reviews_dir)
    events = load_table("events_history", generated)
    valid_events = set(events["event_id"].tolist())

    pdfs = sorted(contracts_dir.glob("*.pdf"))
    assert len(pdfs) == cfg.data.n_retailers
    for pdf in pdfs:
        text = "\n".join(page.extract_text() or "" for page in PdfReader(str(pdf)).pages)
        assert len(text) > 200
        assert "%" in text

    reviews = sorted(reviews_dir.glob("REV-*.md"))
    assert len(reviews) == cfg.data.n_review_docs
    matched_any_event = False
    for rev in reviews:
        body = rev.read_text(encoding="utf-8")
        assert "Review ID:" in body
        if any(ev_id in body for ev_id in valid_events):
            matched_any_event = True
    assert matched_any_event


def test_tiny_config_scale_agnostic(tmp_path):
    """Ensure generator has no hardcoded 40/3/10/208 assumptions."""
    cfg = load_config("config.yaml").model_copy(deep=True)
    cfg.seed = 7
    cfg.data.n_weeks = 52
    cfg.data.n_skus = 6
    cfg.data.n_retailers = 2
    cfg.data.stores_per_retailer = 4
    cfg.data.holdout_store_fraction = 0.25
    cfg.data.n_review_docs = 3
    cfg.data.output_dir = str(tmp_path / "generated")
    cfg.data.ground_truth_dir = str(tmp_path / "ground_truth")
    cfg.data.contracts_dir = str(tmp_path / "contracts")
    cfg.data.reviews_dir = str(tmp_path / "reviews")
    cfg.data.sqlite_path = str(tmp_path / "generated" / "tiny.db")

    summary = generate_from_config(cfg)
    assert summary["row_counts"]["products"] == 6
    assert summary["row_counts"]["stores"] == 8
    assert summary["row_counts"]["holidays"] == 52
    assert summary["row_counts"]["sales_weekly"] == 52 * 8 * 6
    assert summary["n_contract_pdfs"] == 2
    assert summary["n_review_docs"] <= 3
