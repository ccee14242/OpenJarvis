"""Spoken to-do list and notes, stored in one small JSON file.

Nothing here runs a command or touches any other file: items are plain text in
~/.openjarvis/todo.json (100 items of 200 characters per list). Reading is
free; adding, removing and clearing need the secret only the voice router
holds, so the language model cannot change the list on its own.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

ROUTER_KEY = secrets.token_hex(16)
_KINDS = ("task", "note")
_ACTIONS = ("add", "list", "remove", "clear")
_MAX_ITEMS = 100
_MAX_TEXT = 200
_lock = threading.Lock()


def _path() -> Path:
    return Path.home() / ".openjarvis" / "todo.json"


def load_items() -> list:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [
        r for r in data
        if isinstance(r, dict)
        and r.get("kind") in _KINDS
        and isinstance(r.get("id"), str)
        and isinstance(r.get("text"), str)
    ]


def _save(items: list) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(items), encoding="utf-8")
    os.replace(tmp, p)


def _norm(text: str) -> str:
    t = re.sub(r"[^a-z0-9 ]+", " ", str(text).lower())
    t = " ".join(t.split())
    return re.sub(r"^(?:the|a|an|some)\s+", "", t)


def _fail(message: str) -> ToolResult:
    return ToolResult(tool_name="todo_list", content=message, success=False)


def _ok(data: dict) -> ToolResult:
    return ToolResult(tool_name="todo_list", content=json.dumps(data), success=True)


@ToolRegistry.register("todo_list")
class TodoListTool(BaseTool):
    """A to-do list and a notes list kept in one small file."""

    tool_id = "todo_list"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="todo_list",
            description=(
                "Read the user's to-do list or notes. Changes are made only by "
                "the voice command router."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(_ACTIONS)},
                    "kind": {"type": "string", "enum": list(_KINDS)},
                    "text": {"type": "string"},
                    "number": {"type": "integer"},
                },
                "required": ["action"],
            },
            category="system",
            required_capabilities=[],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action") or "").strip().lower()
        kind = str(params.get("kind") or "task").strip().lower()
        if action not in _ACTIONS:
            return _fail("BAD_REQUEST: action")
        if kind not in _KINDS:
            return _fail("BAD_REQUEST: kind")
        if action != "list" and params.get("_router_key") != ROUTER_KEY:
            return _fail("DENIED: only the voice router may change the list")
        try:
            with _lock:
                return self._run(action, kind, params)
        except Exception as exc:
            return _fail("UNAVAILABLE: %s" % type(exc).__name__)

    def _run(self, action: str, kind: str, params: dict) -> ToolResult:
        items = load_items()
        mine = [r for r in items if r["kind"] == kind]
        if action == "list":
            return _ok({"items": [r["text"] for r in mine]})
        if action == "clear":
            _save([r for r in items if r["kind"] != kind])
            return _ok({"cleared": len(mine)})
        if action == "add":
            text = " ".join(str(params.get("text") or "").split()).strip(" .,;:")
            if not text:
                return _fail("BAD_REQUEST: text")
            if len(text) > _MAX_TEXT:
                return _fail("TOO_LONG")
            if any(_norm(r["text"]) == _norm(text) for r in mine):
                return _ok({"added": text, "duplicate": True})
            if len(mine) >= _MAX_ITEMS:
                return _fail("FULL")
            items.append(
                {"id": uuid.uuid4().hex, "kind": kind, "text": text,
                 "created": time.time()}
            )
            _save(items)
            return _ok({"added": text, "duplicate": False})
        # remove
        number = params.get("number")
        if number is not None:
            try:
                n = int(number)
            except (TypeError, ValueError):
                return _fail("BAD_REQUEST: number")
            if n == -1 and mine:
                target = mine[-1]
            elif 1 <= n <= len(mine):
                target = mine[n - 1]
            else:
                return _fail("NOT_FOUND")
        else:
            q = _norm(str(params.get("text") or ""))
            if not q:
                return _fail("BAD_REQUEST: text")
            hits = [r for r in mine if _norm(r["text"]) == q]
            hits = hits or [r for r in mine if q in _norm(r["text"])]
            if not hits:
                return _fail("NOT_FOUND")
            if len(hits) > 1:
                return _fail("AMBIGUOUS: %d" % len(hits))
            target = hits[0]
        _save([r for r in items if r["id"] != target["id"]])
        return _ok({"removed": target["text"]})
