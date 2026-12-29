"""Everyday computer control: volume, media keys and screen lock (Windows).

Sends the same key presses a keyboard's media keys send, and locks the
workstation. Nothing here opens files, runs commands or reaches the network.

Security model: zero required capabilities; the boundary is a fixed list of
actions. The command router asks for a spoken yes before it calls this tool.
"""

from __future__ import annotations

import sys
import time
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_KEYEVENTF_KEYUP = 0x0002
_KEYS = {
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "mute": 0xAD,
    "play_pause": 0xB3,
    "next_track": 0xB0,
    "previous_track": 0xB1,
}
_DONE = {
    "volume_up": "Volume up.",
    "volume_down": "Volume down.",
    "mute": "Mute toggled.",
    "play_pause": "Play or pause sent.",
    "next_track": "Next track.",
    "previous_track": "Previous track.",
    "lock": "Locking the screen.",
}
ACTIONS = tuple(_DONE)
_MAX_STEPS = 10


def _press_key(vk: int, times: int = 1) -> None:
    import ctypes

    user32 = ctypes.windll.user32
    for _ in range(times):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)
        time.sleep(0.01)


def _lock_workstation() -> None:
    import ctypes

    ctypes.windll.user32.LockWorkStation()


@ToolRegistry.register("system_control")
class SystemControlTool(BaseTool):
    """Volume, media keys and screen lock (fixed actions only)."""

    tool_id = "system_control"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="system_control",
            description=(
                "Everyday computer control: volume up or down, mute, play or "
                "pause, next or previous track, lock the screen."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "steps": {
                        "type": "integer",
                        "description": "Volume presses (each is about 2 percent), 1 to 10.",
                    },
                },
                "required": ["action"],
            },
            category="system",
            required_capabilities=[],
        )

    def execute(self, **params: Any) -> ToolResult:
        name = "system_control"
        action = str(params.get("action") or "").strip().lower()
        if action not in _DONE:
            return ToolResult(tool_name=name, content="Unknown action.", success=False)
        if sys.platform != "win32":
            return ToolResult(tool_name=name, content="Only available on Windows.", success=False)
        try:
            steps = max(1, min(_MAX_STEPS, int(params.get("steps") or 5)))
        except (TypeError, ValueError):
            steps = 5
        try:
            if action == "lock":
                _lock_workstation()
            elif action in ("volume_up", "volume_down"):
                _press_key(_KEYS[action], steps)
            else:
                _press_key(_KEYS[action], 1)
        except Exception as exc:
            return ToolResult(
                tool_name=name, content="Could not do that: %s" % type(exc).__name__, success=False
            )
        return ToolResult(tool_name=name, content=_DONE[action], success=True)
