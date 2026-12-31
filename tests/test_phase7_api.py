"""Phase 7 API tests: server-enforced roles, 8 rule checks, rationale, edit-voids-token."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.main import app


client = TestClient(app)


def test_health_and_synthetic_badge():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["synthetic_data"] is True
    assert body["llm_provider"] in ("mock", "gemini")


def test_current_plan_has_rationale_and_all_8_rules():
    r = client.get("/api/plan/current")
    assert r.status_code == 200
    data = r.json()
    ret_plan = next(iter(data["retailer_plans"].values()))
    ev = ret_plan["enriched_events"][0]
    assert len(ev["rationale"]) > 20
    rule_ids = {rc["rule_id"] for rc in ev["rule_checks"]}
    assert rule_ids == {
        "BUDGET",
        "SLOT_LIMIT",
        "MAX_EVENTS_PER_SKU",
        "MIN_GAP",
        "DEPTH_BAND",
        "MARGIN_FLOOR",
        "SUBSTITUTE_OVERLAP",
        "BLACKOUT_WEEKS",
    }


def test_planner_role_forbidden_to_approve_or_writeback():
    r_app = client.post("/api/plan/approve", headers={"X-User-Role": "planner"})
    assert r_app.status_code == 403
    r_wb = client.post("/api/plan/writeback", headers={"X-User-Role": "planner"})
    assert r_wb.status_code == 403
    r_ov = client.post("/api/plan/writeback?override_shadow=true", headers={"X-User-Role": "planner"})
    assert r_ov.status_code == 403


def test_parse_plan_returns_editable_spec_without_running_optimizer():
    r = client.post(
        "/api/plan/parse",
        json={"request_text": "Hold budget, push new flavours, avoid weeks when competitor promotes"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["spec"]["prioritize_new_flavors"] is True
    assert body["spec"]["avoid_competitor_promo_weeks"] is True
    assert len(body["assumptions"]) > 0


def test_quality_endpoint_labels_demo_metrics_honestly():
    r = client.get("/api/quality")
    assert r.status_code == 200
    body = r.json()
    m = body["metrics_vs_targets"]
    assert "demo data" in m["acceptance_label"].lower()
    assert "pipeline runtime only" in m["cycle_time_label"].lower()
    assert m["equal_spend_met"] is False
    assert m["last_year_igp_truth_inr"] is not None
    assert m["optimizer_igp_truth_inr"] is not None
    assert body["genai_sources"]["narrative_rerun"] == "eval/genai/live_narrative_rerun.json"
    assert body["genai_evals"]["narrative_live_fallbacks"] == "0/6"
    assert body["genai_evals"]["my_intents_first_unseen"].startswith("11/20")


def test_llm_provider_toggle_validates_and_never_leaks_key(monkeypatch):
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert isinstance(r_h.json()["gemini_configured"], bool)
    assert "api_key" not in r_h.json()

    r_bad = client.post("/api/llm/provider", json={"provider": "unknown"})
    assert r_bad.status_code == 400

    # Without GEMINI_API_KEY, switching to gemini must fail cleanly with HTTP 400
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("backend.api.main.get_llm_settings", lambda provider_override=None: __import__("backend.llm.client", fromlist=["LLMSettings"]).LLMSettings(provider=provider_override or "mock", api_key=None))
    r_nokey = client.post("/api/llm/provider", json={"provider": "gemini"})
    assert r_nokey.status_code == 400

    # Switching back to mock always succeeds
    r_mock = client.post("/api/llm/provider", json={"provider": "mock"})
    assert r_mock.status_code == 200
    assert r_mock.json()["llm_provider"] == "mock"
    assert "api_key" not in r_mock.json()
