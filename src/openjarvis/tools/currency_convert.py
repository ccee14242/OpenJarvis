"""Currency conversion from open.er-api.com (free, no key or account).

Only currency codes are requested, never the user's message. Rates are cached
for an hour. The reply is JSON for the command router to phrase.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Any, Dict

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_URL = "https://open.er-api.com/v6/latest/USD"
_TTL = 3600.0
_TIMEOUT = 8
_cache: Dict[str, Any] = {"at": 0.0, "rates": None}


def _get_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "OpenJarvis"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _rates() -> Dict[str, float]:
    now = time.time()
    if _cache["rates"] is not None and now - _cache["at"] < _TTL:
        return _cache["rates"]
    data = _get_json(_URL)
    rates = data.get("rates")
    if data.get("result") != "success" or not isinstance(rates, dict):
        raise ValueError("unexpected reply")
    _cache["at"], _cache["rates"] = now, rates
    return rates


@ToolRegistry.register("currency_convert")
class CurrencyConvertTool(BaseTool):
    """Convert an amount between two currencies at today's rate (read-only)."""

    tool_id = "currency_convert"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="currency_convert",
            description="Convert an amount between two currencies by ISO code.",
            parameters={
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Amount to convert."},
                    "from_currency": {"type": "string", "description": "ISO code, e.g. USD."},
                    "to_currency": {"type": "string", "description": "ISO code, e.g. ETB."},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        )

    def execute(self, **params: Any) -> ToolResult:
        name = "currency_convert"
        try:
            amount = float(params.get("amount"))
        except (TypeError, ValueError):
            return ToolResult(tool_name=name, content="BAD_REQUEST", success=False)
        src = str(params.get("from_currency") or "").strip().upper()
        dst = str(params.get("to_currency") or "").strip().upper()
        if not (re.fullmatch(r"[A-Z]{3}", src) and re.fullmatch(r"[A-Z]{3}", dst)):
            return ToolResult(tool_name=name, content="BAD_REQUEST", success=False)
        if abs(amount) >= 1e12:
            return ToolResult(tool_name=name, content="BAD_REQUEST", success=False)
        try:
            rates = _rates()
        except Exception as exc:  # network down, bad reply, timeout
            return ToolResult(
                tool_name=name,
                content="UNAVAILABLE: " + type(exc).__name__,
                success=False,
            )
        for code in (src, dst):
            if not isinstance(rates.get(code), (int, float)) or rates[code] <= 0:
                return ToolResult(
                    tool_name=name, content="NOT_FOUND: " + code, success=False
                )
        value = amount * float(rates[dst]) / float(rates[src])
        return ToolResult(
            tool_name=name,
            content=json.dumps({"value": value, "from": src, "to": dst}),
            success=True,
            metadata={"source": "open.er-api.com"},
        )