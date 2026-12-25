"""Remember, recall and forget short facts for the command router.

Only the command router may call this tool: it must pass ROUTER_KEY, a secret
generated per process, so a model cannot write or delete memory on its own.
Facts go into the same file the memory service reads. They are tagged
"trusted" because the user typed them, and they are scanned for prompt
injection first. Facts the scanner quarantined are never read back.
"""

from __future__ import annotations

import re
import secrets
from typing import Any, List

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

ROUTER_KEY = secrets.token_hex(16)
_MIN_TEXT = 3
_MAX_TEXT = 200
_MAX_RECALL = 3
_STOP_WORDS = frozenset(
    "the and for you your that this with about what have has had are was were "
    "not but from into over did does tell told say said mine".split()
)

_scanner: Any = None
_scanner_tried = False


def _is_flagged(text: str) -> bool:
    global _scanner, _scanner_tried
    if not _scanner_tried:
        _scanner_tried = True
        try:
            from openjarvis.security.injection_scanner import InjectionScanner

            _scanner = InjectionScanner()
        except Exception:
            _scanner = None
    if _scanner is None:
        return False
    try:
        result = _scanner.scan(text)
    except Exception:
        return False
    return result is not None and not getattr(result, "is_clean", True)


def _keywords(text: str) -> List[str]:
    out: List[str] = []
    for word in re.findall(r"[a-z0-9']+", (text or "").lower()):
        word = word.strip("'")
        if len(word) >= 3 and word not in _STOP_WORDS and word not in out:
            out.append(word)
    return out


def _clip(text: str, limit: int = 140) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


@ToolRegistry.register("fact_memory")
class FactMemoryTool(BaseTool):
    """Remember, recall or forget one short fact (router-only)."""

    tool_id = "fact_memory"

    def __init__(self, store: Any = None) -> None:
        self._store = store

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="fact_memory",
            description="Remember, recall or forget a short fact for the user.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["remember", "recall", "forget"],
                        "description": "What to do.",
                    },
                    "text": {
                        "type": "string",
                        "description": "The fact, or the topic to recall or forget.",
                    },
                    "router_key": {
                        "type": "string",
                        "description": "Internal key held by the command router.",
                    },
                },
                "required": ["action"],
            },
            category="memory",
        )

    def _done(self, content: str, status: str, success: bool = True) -> ToolResult:
        return ToolResult(
            tool_name="fact_memory",
            content=content,
            success=success,
            metadata={"status": status},
        )

    def _get_store(self) -> Any:
        if self._store is None:
            from openjarvis.core.config import load_config
            from openjarvis.memory.store import create_fact_store

            memory = getattr(load_config(), "memory", None)
            if memory is None or not getattr(memory, "enabled", False):
                return None
            self._store = create_fact_store(
                getattr(memory, "backend", "local"),
                path=getattr(memory, "facts_path", None),
                max_facts=getattr(memory, "max_facts", 1000),
            )
        return self._store

    def execute(self, **params: Any) -> ToolResult:
        if params.get("router_key") != ROUTER_KEY:
            return self._done("I can't do that, sir.", "refused", False)
        action = str(params.get("action", "")).strip().lower()
        text = " ".join(str(params.get("text", "") or "").split())
        try:
            store = self._get_store()
            if store is None:
                return self._done("My memory is switched off, sir.", "off", False)
            if action == "remember":
                return self._remember(store, text)
            if action == "recall":
                return self._recall(store, text)
            if action == "forget":
                return self._forget(store, text)
        except Exception:
            return self._done("I couldn't reach my memory, sir.", "error", False)
        return self._done("I can't do that, sir.", "refused", False)

    def _remember(self, store: Any, text: str) -> ToolResult:
        if len(text) < _MIN_TEXT:
            return self._done("What should I remember, sir?", "empty", False)
        if len(text) > _MAX_TEXT:
            return self._done(
                "That is too long to remember, sir. Please keep it short.",
                "too_long",
                False,
            )
        if _is_flagged(text):
            return self._done(
                "I won't store that, sir. It reads like an instruction aimed at me.",
                "flagged",
                False,
            )
        from openjarvis.memory.store import TRUST_TRUSTED

        sentence = text[0].upper() + text[1:]
        if sentence[-1] not in ".!?":
            sentence += "."
        if store.add(sentence, source="user-command", trust=TRUST_TRUSTED):
            return self._done("Noted, sir. I'll remember that.", "stored")
        return self._done("I already have that, sir.", "duplicate")

    def _recall(self, store: Any, topic: str) -> ToolResult:
        facts = [f for f in store.list() if f.trusted_for_recall]
        words = _keywords(topic)
        if topic and not words:
            return self._done("I don't have anything stored about that, sir.", "none")
        if words:
            scored = []
            for fact in facts:
                low = fact.text.lower()
                hits = sum(1 for w in words if w in low)
                if hits:
                    scored.append((hits, fact.created_at, fact))
            pool = [s for s in scored if s[0] == len(words)] or scored
            pool.sort(key=lambda s: (s[0], s[1]), reverse=True)
            picked = [s[2] for s in pool[:_MAX_RECALL]]
            if not picked:
                return self._done(
                    "I don't have anything stored about that, sir.", "none"
                )
        else:
            if not facts:
                return self._done("I haven't stored anything yet, sir.", "none")
            picked = sorted(facts, key=lambda f: f.created_at, reverse=True)
            picked = picked[:_MAX_RECALL]
        body = " ".join(_clip(f.text) for f in picked)
        return self._done("Here's what I have, sir. " + body, "found")

    def _forget(self, store: Any, topic: str) -> ToolResult:
        words = _keywords(topic)
        if not words:
            return self._done("Tell me what to forget, sir.", "empty", False)
        facts = store.list()
        matches = [
            (i, f) for i, f in enumerate(facts) if all(w in f.text.lower() for w in words)
        ]
        if not matches:
            return self._done("I don't have a note about that, sir.", "none")
        if len(matches) > 1:
            return self._done(
                "I have %d notes that match, sir. Say a little more so I forget "
                "the right one." % len(matches),
                "ambiguous",
                False,
            )
        remove = getattr(store, "remove", None)
        if remove is None:
            return self._done("I can't forget notes yet, sir.", "unsupported", False)
        index, fact = matches[0]
        if remove(index, fact.text):
            return self._done("Done, sir. I've forgotten that.", "forgotten")
        return self._done(
            "That note changed while I was looking, sir. Please try again.",
            "changed",
            False,
        )
