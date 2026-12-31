"""Code-enforced least-privilege tool permissions per agent (SPEC section 11)."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Set, TypeVar

from backend.agents.state import AgentSQLiteStore


T = TypeVar("T")

ALLOWED_TOOLS: Dict[str, Set[str]] = {
    "orchestrator": {"parse_intent", "route_subagent"},
    "data": {"sql_readonly", "freshness_check"},
    "forecast": {"baseline_predict", "uplift_predict", "interval_sample"},
    "optimization": {"build_candidates", "solve_mip"},
    "constraint": {"check_plan", "read_verified_contracts"},
    "insights": {"rag_search", "read_overrides"},
    "narrative": {"generate_summary", "generate_pitch"},
    "writeback": {"tpm_writeback"},
}


def check_tool_permission(
    agent: str,
    tool: str,
    audit_store: Optional[AgentSQLiteStore] = None,
) -> None:
    """Raise PermissionError if `agent` is not permitted to invoke `tool`."""
    allowed = ALLOWED_TOOLS.get(agent, set())
    if tool not in allowed:
        if audit_store is not None:
            audit_store.log_audit(
                who=agent,
                tool=tool,
                input_obj={"agent": agent, "tool": tool},
                result_status="DENIED",
                latency_ms=0.0,
                detail=f"Forbidden tool call: agent '{agent}' cannot call '{tool}'",
            )
        raise PermissionError(f"Agent '{agent}' is not permitted to call tool '{tool}'.")


def call_with_permission(
    agent: str,
    tool: str,
    fn: Callable[[], T],
    input_summary: Any = None,
    audit_store: Optional[AgentSQLiteStore] = None,
    model_version: Optional[str] = None,
) -> T:
    """Check permission, execute tool callable, and log result to audit_log."""
    check_tool_permission(agent, tool, audit_store=audit_store)
    t0 = time.perf_counter()
    try:
        res = fn()
        if audit_store is not None:
            audit_store.log_audit(
                who=agent,
                tool=tool,
                input_obj=input_summary,
                result_status="OK",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model_version=model_version,
            )
        return res
    except Exception as exc:
        if audit_store is not None:
            audit_store.log_audit(
                who=agent,
                tool=tool,
                input_obj=input_summary,
                result_status="ERROR",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                model_version=model_version,
                detail=f"{type(exc).__name__}: {str(exc)[:200]}",
            )
        raise
