"""Shared ScenarioState and SQLite persistence for agents, audit log, overrides, and write-backs."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.core.constraints import Violation
from backend.llm.intent import ScenarioSpec


class AgentTraceEntry(BaseModel):
    step: str
    agent: str
    status: str
    latency_ms: float
    detail: str = ""
    ts: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


class OverrideRecord(BaseModel):
    override_id: str
    plan_hash: str
    event_id: str
    retailer: str
    sku: str
    action: str  # "accept" | "edit" | "reject"
    reason_code: str
    free_text: str = ""
    actor: str = "planner"
    created_at: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


class WritebackRecord(BaseModel):
    idempotency_key: str
    plan_hash: str
    approver: str
    n_events: int
    retailers: List[str]
    status: str
    created_at: str


class ScenarioState(BaseModel):
    """Shared JSON scenario state read and written by every agent (never chat history)."""

    scenario_id: str
    request_text: str
    spec: Optional[ScenarioSpec] = None
    data_snapshot_id: Optional[str] = None
    freshness_ok: bool = False
    freshness_note: str = ""
    retailer_plans: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    assumptions: List[str] = Field(default_factory=list)
    priority_profit_costs: Dict[str, float] = Field(default_factory=dict)
    violations: List[Violation] = Field(default_factory=list)
    loop_count: int = 0
    max_loops: int = 3
    insights: List[Dict[str, Any]] = Field(default_factory=list)
    narratives: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    plan_hash: Optional[str] = None
    approval_token: Optional[str] = None
    approval_info: Optional[Dict[str, Any]] = None
    writeback_result: Optional[Dict[str, Any]] = None
    halted_reason: Optional[str] = None
    shadow_mode: bool = False
    trace: List[AgentTraceEntry] = Field(default_factory=list)


def hash_input(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class AgentSQLiteStore:
    """SQLite store for scenarios, tool audit log, overrides, and idempotent write-backs."""

    def __init__(self, db_path: str | Path = "data/generated/agent_state.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS scenarios (
                    scenario_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    who TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    result_status TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    model_version TEXT,
                    detail TEXT
                );

                CREATE TABLE IF NOT EXISTS overrides (
                    override_id TEXT PRIMARY KEY,
                    plan_hash TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    retailer TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    free_text TEXT,
                    actor TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS writebacks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    plan_hash TEXT NOT NULL,
                    approver TEXT NOT NULL,
                    n_events INTEGER NOT NULL,
                    retailers_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verified_contracts (
                    retailer_id TEXT PRIMARY KEY,
                    contract_json TEXT NOT NULL,
                    verified_by TEXT,
                    verified_at TEXT
                );
                """
            )
            conn.commit()

    def save_state(self, state: ScenarioState) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO scenarios (scenario_id, state_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(scenario_id) DO UPDATE SET state_json=excluded.state_json, updated_at=excluded.updated_at",
                (state.scenario_id, state.model_dump_json(), now),
            )
            conn.commit()

    def load_state(self, scenario_id: str) -> Optional[ScenarioState]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT state_json FROM scenarios WHERE scenario_id = ?", (scenario_id,)
            ).fetchone()
        if row is None:
            return None
        return ScenarioState.model_validate_json(row["state_json"])

    def log_audit(
        self,
        who: str,
        tool: str,
        input_obj: Any,
        result_status: str,
        latency_ms: float,
        model_version: Optional[str] = None,
        detail: str = "",
    ) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, who, tool, input_hash, result_status, latency_ms, model_version, detail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (ts, who, tool, hash_input(input_obj), result_status, round(latency_ms, 2), model_version, detail[:300]),
            )
            conn.commit()

    def list_audit(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT ts, who, tool, input_hash, result_status, latency_ms, model_version, detail "
                "FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_override(self, rec: OverrideRecord) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO overrides "
                "(override_id, plan_hash, event_id, retailer, sku, action, reason_code, free_text, actor, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rec.override_id, rec.plan_hash, rec.event_id, rec.retailer,
                    rec.sku, rec.action, rec.reason_code, rec.free_text, rec.actor, rec.created_at,
                ),
            )
            conn.commit()

    def list_overrides(self, sku: Optional[str] = None, retailer: Optional[str] = None) -> List[OverrideRecord]:
        sql = "SELECT * FROM overrides WHERE 1=1"
        params: List[Any] = []
        if sku:
            sql += " AND sku = ?"
            params.append(sku)
        if retailer:
            sql += " AND retailer = ?"
            params.append(retailer)
        sql += " ORDER BY created_at DESC"
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [OverrideRecord(**dict(r)) for r in rows]

    def record_writeback(
        self,
        idempotency_key: str,
        plan_hash: str,
        approver: str,
        n_events: int,
        retailers: List[str],
        payload: Dict[str, Any],
    ) -> tuple[bool, WritebackRecord]:
        """Insert write-back row idempotently using UNIQUE(idempotency_key).

        Returns:
            (already_written, record)
        """
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._conn() as conn:
            try:
                conn.execute(
                    "INSERT INTO writebacks "
                    "(idempotency_key, plan_hash, approver, n_events, retailers_json, payload_json, status, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        idempotency_key, plan_hash, approver, n_events,
                        json.dumps(sorted(retailers)), json.dumps(payload), "WRITTEN", now,
                    ),
                )
                conn.commit()
                return False, WritebackRecord(
                    idempotency_key=idempotency_key,
                    plan_hash=plan_hash,
                    approver=approver,
                    n_events=n_events,
                    retailers=sorted(retailers),
                    status="WRITTEN",
                    created_at=now,
                )
            except sqlite3.IntegrityError:
                row = conn.execute(
                    "SELECT * FROM writebacks WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                return True, WritebackRecord(
                    idempotency_key=row["idempotency_key"],
                    plan_hash=row["plan_hash"],
                    approver=row["approver"],
                    n_events=int(row["n_events"]),
                    retailers=json.loads(row["retailers_json"]),
                    status=row["status"],
                    created_at=row["created_at"],
                )

    def count_writebacks(self) -> int:
        with self._conn() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM writebacks").fetchone()[0])

    def save_verified_contract(self, retailer_id: str, contract_dict: Dict[str, Any], verified_by: str) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO verified_contracts (retailer_id, contract_json, verified_by, verified_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(retailer_id) DO UPDATE SET contract_json=excluded.contract_json, "
                "verified_by=excluded.verified_by, verified_at=excluded.verified_at",
                (retailer_id, json.dumps(contract_dict), verified_by, now),
            )
            conn.commit()

    def load_verified_contracts(self) -> Dict[str, Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT retailer_id, contract_json FROM verified_contracts").fetchall()
        return {r["retailer_id"]: json.loads(r["contract_json"]) for r in rows}
