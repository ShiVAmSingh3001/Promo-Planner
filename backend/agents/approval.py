"""Canonical paise plan hashing, HMAC approval tokens, and idempotent mock TPM write-back.

Hard rules (AGENTS.md):
- Rule 4: Nothing is written back without a valid signed approval token matching
  the exact plan. Write-back is idempotent (UNIQUE constraint in SQLite).
- Rule 5: A plan with open violations cannot be approved.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, List, Optional

from backend.agents.permissions import call_with_permission
from backend.agents.state import AgentSQLiteStore, WritebackRecord
from backend.core.constraints import Violation
from backend.llm.client import load_dotenv_file


def _to_paise(amount_inr: float) -> int:
    """Round rupee amount to integer paise for float-stable canonical hashing."""
    return int(round(float(amount_inr) * 100.0))


def _get_secret() -> str:
    load_dotenv_file()
    secret = os.environ.get("APPROVAL_SECRET", "")
    if not secret:
        # Local offline fallback for test runs only when .env is absent
        secret = "offline-test-secret-do-not-use-in-prod"
    return secret


def compute_plan_hash(retailer_plans: Dict[str, Dict[str, Any]]) -> str:
    """Compute canonical SHA-256 hash over plan events (sorted keys, integer paise)."""
    canonical_events: List[Dict[str, Any]] = []
    for ret_id in sorted(retailer_plans.keys()):
        plan = retailer_plans[ret_id]
        for ev in plan.get("selected_events", []):
            reg_p = float(ev["regular_price"])
            ws_p = float(ev["wholesale_price"])
            cost_p = float(ev["unit_cost"])
            fees = float(ev.get("fees_inr", 0.0))
            canonical_events.append(
                {
                    "retailer": str(ev["retailer"]),
                    "sku": str(ev["sku"]),
                    "week_in_quarter": int(ev["week_in_quarter"]),
                    "mechanic": str(ev.get("mechanic", "price_off")),
                    "depth_bp": int(round(float(ev["depth"]) * 10000.0)),
                    "display": int(ev.get("display", 0)),
                    "feature": int(ev.get("feature", 0)),
                    "regular_price_paise": _to_paise(reg_p),
                    "wholesale_price_paise": _to_paise(ws_p),
                    "unit_cost_paise": _to_paise(cost_p),
                    "funding_bp": int(round(float(ev["funding_share"]) * 10000.0)),
                    "fees_paise": _to_paise(fees),
                    "baseline_units_x100": int(round(float(ev["baseline_units"]) * 100.0)),
                    "promo_units_x100": int(round(float(ev["promo_units"]) * 100.0)),
                }
            )
    canonical_events.sort(key=lambda e: (e["retailer"], e["sku"], e["week_in_quarter"], e["depth_bp"]))
    raw = json.dumps(canonical_events, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def issue_approval_token(
    plan_hash: str,
    approver: str,
    role: str,
    open_violations: List[Violation],
    ttl_seconds: int = 3600,
    secret: Optional[str] = None,
) -> str:
    """Issue an HMAC-SHA256 approval token (manager role + zero violations required)."""
    if role != "manager":
        raise PermissionError("Only a category manager role can approve a promotion plan.")
    if open_violations:
        raise ValueError(
            f"Cannot approve plan with {len(open_violations)} open constraint violation(s)."
        )
    if not approver.strip():
        raise ValueError("Approver identity is required.")

    payload = {
        "plan_hash": plan_hash,
        "approver": approver.strip(),
        "role": role,
        "expires_at": int(time.time()) + int(ttl_seconds),
    }
    payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    key = (secret or _get_secret()).encode("utf-8")
    sig = hmac.new(key, payload_bytes, hashlib.sha256).hexdigest()
    b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii")
    return f"{b64}.{sig}"


def verify_approval_token(
    token: str,
    expected_plan_hash: str,
    secret: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify HMAC signature, expiry, role, and exact plan_hash match."""
    if not token or "." not in token:
        raise PermissionError("Missing or malformed approval token.")
    b64, sig = token.rsplit(".", 1)
    try:
        payload_bytes = base64.urlsafe_b64decode(b64.encode("ascii"))
    except Exception as exc:
        raise PermissionError("Invalid approval token encoding.") from exc

    key = (secret or _get_secret()).encode("utf-8")
    expected_sig = hmac.new(key, payload_bytes, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise PermissionError("Approval token signature mismatch.")

    payload = json.loads(payload_bytes.decode("utf-8"))
    if int(payload.get("expires_at", 0)) < int(time.time()):
        raise PermissionError("Approval token has expired.")
    if payload.get("role") != "manager":
        raise PermissionError("Approval token role is not manager.")
    if payload.get("plan_hash") != expected_plan_hash:
        raise PermissionError("Plan was modified after approval; token is void.")
    return payload


def execute_idempotent_writeback(
    retailer_plans: Dict[str, Dict[str, Any]],
    open_violations: List[Violation],
    approval_token: Optional[str],
    store: AgentSQLiteStore,
    shadow_mode: bool = False,
    secret: Optional[str] = None,
) -> Dict[str, Any]:
    """Push an approved plan to the mock TPM API idempotently (key = plan_hash)."""
    if shadow_mode:
        store.log_audit(
            who="writeback",
            tool="tpm_writeback",
            input_obj={"shadow_mode": True},
            result_status="BLOCKED_SHADOW_MODE",
            latency_ms=0.0,
            detail="Shadow mode active; write-back disabled.",
        )
        return {
            "status": "BLOCKED_SHADOW_MODE",
            "written": False,
            "already_written": False,
            "message": "Shadow mode is enabled; plan was not written to the retailer system.",
        }

    if open_violations:
        raise ValueError(f"Cannot write back plan with {len(open_violations)} open violation(s).")
    if not approval_token:
        raise PermissionError("Write-back requires a valid signed human approval token.")

    plan_hash = compute_plan_hash(retailer_plans)
    token_payload = verify_approval_token(approval_token, expected_plan_hash=plan_hash, secret=secret)

    n_events = sum(len(p.get("selected_events", [])) for p in retailer_plans.values())
    retailers = sorted(retailer_plans.keys())

    def _do_write() -> tuple[bool, WritebackRecord]:
        return store.record_writeback(
            idempotency_key=plan_hash,
            plan_hash=plan_hash,
            approver=token_payload["approver"],
            n_events=n_events,
            retailers=retailers,
            payload=retailer_plans,
        )

    already_written, rec = call_with_permission(
        agent="writeback",
        tool="tpm_writeback",
        fn=_do_write,
        input_summary={"plan_hash": plan_hash, "n_events": n_events},
        audit_store=store,
    )
    return {
        "status": "ALREADY_WRITTEN" if already_written else "WRITTEN",
        "written": not already_written,
        "already_written": already_written,
        "idempotency_key": rec.idempotency_key,
        "plan_hash": rec.plan_hash,
        "approver": rec.approver,
        "n_events": rec.n_events,
        "retailers": rec.retailers,
        "created_at": rec.created_at,
    }
