"""Current weather and today's or tomorrow's outlook from Open-Meteo (no key).

Only a city name and its coordinates are sent to the service, never the
user's message. The reply is one short sentence meant to be spoken.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_GEO = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST = "https://api.open-meteo.com/v1/forecast"
_TIMEOUT = 8
_MAX_CITY = 60

_WMO = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy",
    51: "drizzling", 53: "drizzling", 55: "drizzling",
    56: "freezing drizzle", 57: "freezing drizzle",
    61: "lightly raining", 63: "raining", 65: "raining heavily",
    66: "freezing rain", 67: "freezing rain",
    71: "lightly snowing", 73: "snowing", 75: "snowing heavily",
    77: "snowing", 80: "showery", 81: "showery", 82: "showery heavily",
    85: "snow showers", 86: "snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail",
    99: "thunderstorms with hail",
}


def _get_json(url: str) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "OpenJarvis"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _clean_city(text: str) -> str:
    text = " ".join((text or "").replace("\n", " ").split())
    text = text.split(",")[0].strip()
    return text[:_MAX_CITY]


def _config_defaults() -> tuple:
    city, units = "", ""
    try:
        from openjarvis.core.config import load_config

        cfg = load_config().tools.weather
        city = (cfg.default_location or "").strip()
        units = (cfg.units or "").strip().lower()
    except Exception:
        pass
    units = os.environ.get("JARVIS_WEATHER_UNITS", units).strip().lower()
    return city, units


def _num(value: Any) -> Optional[int]:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _deg(n: int) -> str:
    """Say a temperature: '1 degree', '58 degrees', 'minus 3 degrees'."""
    word = "degree" if abs(n) == 1 else "degrees"
    return ("minus %d %s" % (-n, word)) if n < 0 else ("%d %s" % (n, word))


def _bare(n: int) -> str:
    return _deg(n).rsplit(" ", 1)[0]


def _rain(p: Optional[int]) -> Optional[str]:
    if p is None:
        return None
    if p >= 70:
        return "rain likely"
    if p <= 5:
        return "no rain expected"
    return "a %d percent chance of rain" % p


def _at(values: Any, i: int) -> Any:
    try:
        return values[i]
    except (TypeError, IndexError, KeyError):
        return None


def _join(parts: list) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


@ToolRegistry.register("open_meteo_weather")
class OpenMeteoWeatherTool(BaseTool):
    """Look up the weather for a city (keyless, read-only)."""

    tool_id = "open_meteo_weather"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="open_meteo_weather",
            description="Get the weather for a city, for today or tomorrow.",
            parameters={
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name."},
                    "units": {
                        "type": "string",
                        "description": "imperial or metric.",
                    },
                    "day": {
                        "type": "string",
                        "description": "today or tomorrow.",
                    },
                },
            },
        )

    def execute(self, **params: Any) -> ToolResult:
        name = "open_meteo_weather"
        default_city, default_units = _config_defaults()
        city = _clean_city(str(params.get("location") or "")) or default_city
        if not city:
            return ToolResult(
                tool_name=name, content="NO_LOCATION", success=False
            )
        units = str(params.get("units") or default_units or "imperial").lower()
        imperial = units != "metric"
        tomorrow = str(params.get("day") or "today").lower() == "tomorrow"
        idx = 1 if tomorrow else 0
        try:
            geo = _get_json(
                _GEO + "?" + urllib.parse.urlencode(
                    {"name": city, "count": 1, "language": "en", "format": "json"}
                )
            )
            found = (geo.get("results") or [None])[0]
            if not found:
                return ToolResult(
                    tool_name=name, content="NOT_FOUND: " + city, success=False
                )
            query = {
                "latitude": found["latitude"],
                "longitude": found["longitude"],
                "current": "temperature_2m,weather_code",
                "daily": (
                    "temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,weather_code"
                ),
                "temperature_unit": "fahrenheit" if imperial else "celsius",
                "timezone": "auto",
                "forecast_days": 2,
            }
            data = _get_json(_FORECAST + "?" + urllib.parse.urlencode(query))
        except Exception as exc:  # network down, bad reply, timeout
            return ToolResult(
                tool_name=name,
                content="UNAVAILABLE: " + type(exc).__name__,
                success=False,
            )
        cur = data.get("current") or {}
        daily = data.get("daily") or {}
        place = str(found.get("name") or city)
        high = _num(_at(daily.get("temperature_2m_max"), idx))
        low = _num(_at(daily.get("temperature_2m_min"), idx))
        rain = _rain(_num(_at(daily.get("precipitation_probability_max"), idx)))
        meta = {"city": place, "units": "imperial" if imperial else "metric"}
        if tomorrow:
            if high is None and low is None:
                return ToolResult(
                    tool_name=name, content="UNAVAILABLE", success=False
                )
            sky = _WMO.get(_num(_at(daily.get("weather_code"), idx)), "")
            text = "Tomorrow in " + place
            text += (" will be " + sky) if sky else ""
            parts = []
            if high is not None:
                parts.append("a high of " + _bare(high))
            if low is not None:
                parts.append("a low of " + _bare(low))
            if rain:
                parts.append(rain)
            text += (", with " if sky else " expect ") + _join(parts)
            return ToolResult(
                tool_name=name, content=text + ".", success=True, metadata=meta
            )
        temp = _num(cur.get("temperature_2m"))
        if temp is None:
            return ToolResult(tool_name=name, content="UNAVAILABLE", success=False)
        sky = _WMO.get(_num(cur.get("weather_code")), "")
        text = "It's " + _deg(temp)
        if sky:
            text += " and " + sky
        text += " in " + place
        parts = []
        if high is not None:
            parts.append("a high of " + _bare(high))
        if rain:
            parts.append(rain)
        if parts:
            text += ", with " + _join(parts)
        return ToolResult(
            tool_name=name, content=text + ".", success=True, metadata=meta
        )