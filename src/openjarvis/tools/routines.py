"""Routines: named lists of apps and folders that one voice command opens.

Example: "add notepad to my work day routine", then "start my work day".

This tool only STORES the lists in ~/.openjarvis/routines.json. It opens
nothing itself: the voice router runs a routine step by step through the same
audited tools as "open notepad" and "open my downloads", after asking you yes
or no once for the whole list. So a routine can never do more than those
commands can, and the capability policy and audit log apply to every step.

Security model: zero required capabilities; the boundary is in this file --
fixed step types (an app name or one of five known folders), short plain names,
small limits, and changing anything needs the secret only the voice router
holds. The audit log records only that the tool ran, never the names.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

ROUTER_KEY = secrets.token_hex(16)
_ACTIONS = ("list", "show", "add", "remove", "delete")
_FOLDERS = ("downloads", "documents", "desktop", "pictures", "screenshots")
_MAX_ROUTINES = 10
_MAX_STEPS = 8
_NAME_RE = re.compile(r"^[a-z0-9]+(?: [a-z0-9]+){0,2}$")
_APP_RE = re.compile(r"^[a-z0-9][a-z0-9 .+\-]{0,29}$")
_lock = threading.Lock()


def _path() -> Path:
    return Path.home() / ".openjarvis" / "routines.json"


def _fail(message: str) -> ToolResult:
    return ToolResult(tool_name="routines", content=message, success=False)


def _ok(data: dict) -> ToolResult:
    return ToolResult(tool_name="routines", content=json.dumps(data), success=True)


def _load() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    clean = {}
    if isinstance(data, dict):
        for name, steps in data.items():
            if not (isinstance(name, str) and _NAME_RE.match(name) and isinstance(steps, list)):
                continue
            good = []
            for s in steps[:_MAX_STEPS]:
                if not isinstance(s, dict):
                    continue
                kind, target = s.get("kind"), s.get("name")
                if kind == "folder" and target in _FOLDERS:
                    good.append({"kind": "folder", "name": target})
                elif kind == "app" and isinstance(target, str) and _APP_RE.match(target):
                    good.append({"kind": "app", "name": target})
            clean[name] = good
    return clean


def _save(data: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _norm(text: Any) -> str:
    return " ".join(str(text or "").lower().split())


@ToolRegistry.register("routines")
class RoutinesTool(BaseTool):
    """Store named lists of apps and folders for one-command start-ups."""

    tool_id = "routines"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="routines",
            description=(
                "Keep named routines: short lists of apps and folders that the "
                "voice router opens on request. Only the voice router may change them."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(_ACTIONS)},
                    "routine": {"type": "string"},
                    "kind": {"type": "string", "enum": ["app", "folder"]},
                    "name": {"type": "string"},
                },
                "required": ["action"],
            },
            category="system",
            required_capabilities=[],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action") or "").strip().lower()
        if action not in _ACTIONS:
            return _fail("BAD_REQUEST: action")
        if action in ("add", "remove", "delete") and params.get("_router_key") != ROUTER_KEY:
            return _fail("DENIED: only the voice router may do this")
        try:
            with _lock:
                data = _load()
                if action == "list":
                    return _ok({"routines": {k: len(v) for k, v in data.items()}})
                routine = _norm(params.get("routine"))
                if not _NAME_RE.match(routine):
                    return _fail("BAD_NAME")
                if action == "show":
                    if routine not in data:
                        return _fail("NOT_FOUND")
                    return _ok({"routine": routine, "steps": data[routine]})
                if action == "delete":
                    if routine not in data:
                        return _fail("NOT_FOUND")
                    del data[routine]
                    _save(data)
                    return _ok({"deleted": routine})
                kind = str(params.get("kind") or "").strip().lower()
                target = _norm(params.get("name"))
                if kind == "folder":
                    if target not in _FOLDERS:
                        return _fail("BAD_TARGET")
                elif kind == "app":
                    if not _APP_RE.match(target):
                        return _fail("BAD_TARGET")
                else:
                    return _fail("BAD_REQUEST: kind")
                if action == "remove":
                    steps = data.get(routine)
                    if steps is None:
                        return _fail("NOT_FOUND")
                    kept = [s for s in steps if not (s["kind"] == kind and s["name"] == target)]
                    if len(kept) == len(steps):
                        return _fail("NOT_FOUND")
                    if kept:
                        data[routine] = kept
                    else:
                        del data[routine]  # an empty routine is just gone
                    _save(data)
                    return _ok({"removed": target, "left": len(kept)})
                # add
                if routine not in data and len(data) >= _MAX_ROUTINES:
                    return _fail("TOO_MANY")
                steps = data.setdefault(routine, [])
                if any(s["kind"] == kind and s["name"] == target for s in steps):
                    return _fail("DUPLICATE")
                if len(steps) >= _MAX_STEPS:
                    return _fail("FULL")
                steps.append({"kind": kind, "name": target})
                _save(data)
                return _ok({"routine": routine, "steps": len(steps)})
        except OSError:
            return _fail("UNAVAILABLE: storage")
        except Exception as exc:
            return _fail("UNAVAILABLE: %s" % type(exc).__name__)
