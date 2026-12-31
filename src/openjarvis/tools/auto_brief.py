"""On/off switch for the automatic morning briefing.

The listener gives the morning briefing by itself once a day. This tool only
creates or removes one flag file, ~/.openjarvis/auto_brief.off, which the
listener checks. Reading the state is free; turning it on or off needs the
secret only the voice router holds.
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

ROUTER_KEY = secrets.token_hex(16)
_ACTIONS = ("status", "on", "off")


def _flag() -> Path:
    return Path.home() / ".openjarvis" / "auto_brief.off"


@ToolRegistry.register("auto_brief")
class AutoBriefTool(BaseTool):
    """Turn the automatic morning briefing on or off."""

    tool_id = "auto_brief"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="auto_brief",
            description=(
                "Report whether the automatic morning briefing is on. Turning "
                "it on or off is done only by the voice command router."
            ),
            parameters={
                "type": "object",
                "properties": {"action": {"type": "string", "enum": list(_ACTIONS)}},
                "required": ["action"],
            },
            category="system",
            required_capabilities=[],
        )

    def execute(self, **params: Any) -> ToolResult:
        name = "auto_brief"
        action = str(params.get("action") or "").strip().lower()
        if action not in _ACTIONS:
            return ToolResult(tool_name=name, content="BAD_REQUEST: action", success=False)
        if action != "status" and params.get("_router_key") != ROUTER_KEY:
            return ToolResult(
                tool_name=name,
                content="DENIED: only the voice router may change this",
                success=False,
            )
        try:
            flag = _flag()
            if action == "off":
                flag.parent.mkdir(parents=True, exist_ok=True)
                flag.write_text("off", encoding="utf-8")
            elif action == "on":
                flag.unlink(missing_ok=True)
            enabled = not flag.exists()
        except Exception as exc:
            return ToolResult(
                tool_name=name,
                content="UNAVAILABLE: %s" % type(exc).__name__,
                success=False,
            )
        return ToolResult(tool_name=name, content=json.dumps({"enabled": enabled}), success=True)
