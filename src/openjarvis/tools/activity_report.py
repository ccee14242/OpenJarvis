"""Read-only summary of the audit log: which tools ran, failed or were blocked.

Opens the audit database read-only and reads only tool_executed and
tool_blocked rows (tool name and outcome). It never reads the other event
types, never writes, and returns no user text.

Security model: zero required capabilities; the boundary is that it can only
read those two row types from one fixed file.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_SELF = "activity_report"
_PERIODS = ("today", "week")
_TOOL_RE = re.compile(r"tool=(\S*)")
_LIST_CAP = 50


def _audit_path() -> str:
    return os.path.join(os.path.expanduser("~"), ".openjarvis", "audit.db")


def _since(period: str) -> float:
    now = datetime.now()
    if period == "week":
        return (now - timedelta(days=7)).timestamp()
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def _read_rows(since: float):
    path = _audit_path()
    if not os.path.exists(path):
        raise FileNotFoundError("audit log")
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5)
    try:
        return con.execute(
            "SELECT timestamp, event_type, content_preview, action_taken "
            "FROM security_events WHERE timestamp >= ? "
            "AND event_type IN ('tool_executed', 'tool_blocked') "
            "ORDER BY timestamp",
            (since,),
        ).fetchall()
    finally:
        con.close()


def verify_chain() -> dict:
    """Recompute the audit log's hash chain, read-only (same rule as AuditLogger).

    Hashes every row to check the links, but returns only counts and the id of
    the first broken row, never any row content.
    """
    path = _audit_path()
    if not os.path.exists(path):
        raise FileNotFoundError("audit log")
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5)
    try:
        rows = con.execute(
            "SELECT id, timestamp, event_type, findings_json, content_preview,"
            " action_taken, row_hash, prev_hash FROM security_events ORDER BY id"
        ).fetchall()
    finally:
        con.close()
    expected_prev = ""
    checked = skipped = 0
    for rid, ts, etype, fj, preview, action, stored_hash, stored_prev in rows:
        if not stored_hash:
            skipped += 1
            continue
        hash_input = f"{stored_prev}|{ts}|{etype}|{fj}|{preview}|{action}"
        computed = hashlib.sha256(hash_input.encode()).hexdigest()
        if stored_prev != expected_prev or computed != stored_hash:
            return {"intact": False, "rows": checked, "first_bad": rid, "skipped": skipped}
        expected_prev = stored_hash
        checked += 1
    return {"intact": True, "rows": checked, "first_bad": None, "skipped": skipped}



def summarize(rows) -> dict:
    ok = failed = blocked = 0
    by_tool: dict = {}
    blocked_items = []
    for _ts, etype, preview, action in rows:
        match = _TOOL_RE.match(preview or "")
        tool = match.group(1) if match else "unknown"
        if tool == _SELF:
            continue
        if etype == "tool_blocked":
            blocked += 1
            blocked_items.append([tool, action or ""])
        else:
            by_tool[tool] = by_tool.get(tool, 0) + 1
            if action == "success":
                ok += 1
            else:
                failed += 1
    ranked = sorted(by_tool.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "total": ok + failed,
        "ok": ok,
        "failed": failed,
        "blocked": blocked,
        "by_tool": [[n, c] for n, c in ranked[:_LIST_CAP]],
        "blocked_items": blocked_items[:_LIST_CAP],
    }


@ToolRegistry.register("activity_report")
class ActivityReportTool(BaseTool):
    """Read-only counts of recent tool activity from the audit log."""

    tool_id = "activity_report"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="activity_report",
            description=(
                "Summarize which tools ran, failed or were blocked today or "
                "in the past week, from the audit log. Read-only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "period": {"type": "string", "enum": list(_PERIODS)},
                    "action": {"type": "string", "enum": ["report", "verify"]},
                },
            },
            category="system",
            required_capabilities=[],
        )

    def execute(self, **params: Any) -> ToolResult:
        name = "activity_report"
        if str(params.get("action") or "report").strip().lower() == "verify":
            try:
                return ToolResult(
                    tool_name=name, content=json.dumps(verify_chain()), success=True
                )
            except Exception as exc:
                return ToolResult(
                    tool_name=name,
                    content="UNAVAILABLE: %s" % type(exc).__name__,
                    success=False,
                )
        period = str(params.get("period") or "today").strip().lower()
        if period not in _PERIODS:
            period = "today"
        try:
            data = summarize(_read_rows(_since(period)))
        except Exception as exc:
            return ToolResult(
                tool_name=name,
                content="UNAVAILABLE: %s" % type(exc).__name__,
                success=False,
            )
        data["period"] = period
        return ToolResult(tool_name=name, content=json.dumps(data), success=True)
