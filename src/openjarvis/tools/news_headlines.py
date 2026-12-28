"""Spoken-friendly news headlines from public RSS feeds (no key or account).

Top stories come from the BBC News feed. A topic search uses Google News RSS.
Only the topic words are sent. The feed text is parsed with plain pattern
matching (no XML engine) and size-capped; headlines are only ever spoken.
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

_TOP = "https://feeds.bbci.co.uk/news/rss.xml"
_SEARCH = "https://news.google.com/rss/search"
_TIMEOUT = 8
_MAX_BYTES = 1_000_000
_MAX_TITLE = 160
_ITEM = re.compile(r"<item\b.*?</item>", re.S)
_TITLE = re.compile(r"<title\b[^>]*>(.*?)</title>", re.S)
_TOPIC_OK = re.compile(r"[A-Za-z0-9 .'&-]{2,40}")


def _get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "OpenJarvis"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310
        return resp.read(_MAX_BYTES).decode("utf-8", errors="replace")


def _fetch(url: str) -> str:
    """One automatic retry: a single dropped connection should not be spoken."""
    try:
        return _get_text(url)
    except Exception:
        time.sleep(0.5)
        return _get_text(url)


def _clean(raw: str) -> str:
    raw = raw.strip()
    m = re.fullmatch(r"<!\[CDATA\[(.*)\]\]>", raw, re.S)
    if m:
        raw = m.group(1)
    text = re.sub(r"<[^>]+>", "", html.unescape(raw))
    text = "".join(ch for ch in text if ch.isprintable())
    return " ".join(text.split())[:_MAX_TITLE]


def _parse(feed: str, want: int, with_source: bool) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    seen = set()
    for block in _ITEM.findall(feed):
        m = _TITLE.search(block)
        if not m:
            continue
        title = _clean(m.group(1))
        source = ""
        if with_source and " - " in title:
            title, source = title.rsplit(" - ", 1)
            title, source = title.strip(), source.strip()
            source = re.sub(r"\s*\([^)]*\)", "", source).strip()
        if len(title) < 8 or title.lower() in seen:
            continue
        seen.add(title.lower())
        items.append({"title": title, "source": source})
        if len(items) >= want:
            break
    return items


@ToolRegistry.register("news_headlines")
class NewsHeadlinesTool(BaseTool):
    """Fetch a few current headlines, top stories or about a topic (read-only)."""

    tool_id = "news_headlines"
    is_local = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="news_headlines",
            description="Get a few current news headlines, optionally about a topic.",
            parameters={
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Optional topic."},
                    "count": {"type": "integer", "description": "1 to 5."},
                },
            },
        )

    def execute(self, **params: Any) -> ToolResult:
        name = "news_headlines"
        topic = " ".join(str(params.get("topic") or "").split())
        if topic and not _TOPIC_OK.fullmatch(topic):
            return ToolResult(tool_name=name, content="BAD_REQUEST", success=False)
        try:
            count = max(1, min(5, int(params.get("count") or 3)))
        except (TypeError, ValueError):
            count = 3
        if topic:
            url = _SEARCH + "?" + urllib.parse.urlencode(
                {"q": topic, "hl": "en-US", "gl": "US", "ceid": "US:en"}
            )
            label = "Google News"
        else:
            url, label = _TOP, "the BBC"
        try:
            items = _parse(_fetch(url), count, with_source=bool(topic))
        except Exception as exc:  # network down, bad reply, timeout
            return ToolResult(
                tool_name=name,
                content="UNAVAILABLE: " + type(exc).__name__,
                success=False,
            )
        if not items:
            return ToolResult(tool_name=name, content="NOT_FOUND", success=False)
        return ToolResult(
            tool_name=name,
            content=json.dumps({"label": label, "topic": topic, "items": items}),
            success=True,
        )