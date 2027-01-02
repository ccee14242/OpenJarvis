"""Think harder: one slow question to a bigger local model, in the background.

Talks only to your own Ollama on 127.0.0.1 and only to one fixed model
(JARVIS_DEEP_MODEL, default qwen3.5:9b). One question at a time. The voice
router runs it on a background thread and speaks the answer when it is ready.

Security model: zero required capabilities; the boundary is in this file --
fixed loopback address, fixed model, answer capped at a few sentences, and
starting or cancelling needs the secret only the voice router holds. The last
question and answer are kept in ~/.openjarvis/last_deep_answer.json (local);
the audit log records only that the tool ran, never the question.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import socket
import threading
import time
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

ROUTER_KEY = secrets.token_hex(16)
_ACTIONS = ("ask", "cancel", "status", "last")
_HOST = "127.0.0.1"
_PORT = 11434
_TIMEOUT = 900.0
_MAX_QUESTION = 600
_MAX_ANSWER = 1500
_SYSTEM = (
    "You are Jarvis, a careful assistant. Answer in at most five short sentences "
    "of plain spoken English, with no lists, headings or markdown. If you are "
    "not sure, say so instead of guessing."
)
_lock = threading.Lock()
_state = {"busy": False, "cancelled": False}


def _model() -> str:
    return os.environ.get("JARVIS_DEEP_MODEL", "").strip() or "qwen3.5:9b"


def _threads() -> int:
    try:
        return max(1, int(os.environ.get("JARVIS_DEEP_THREADS", "")))
    except ValueError:
        return max(2, (os.cpu_count() or 4) // 2 - 1)  # leave a core for the rest


def _last_path() -> Path:
    return Path.home() / ".openjarvis" / "last_deep_answer.json"


def _installed(model: str) -> bool:
    conn = http.client.HTTPConnection(_HOST, _PORT, timeout=5)
    try:
        conn.request("GET", "/api/tags")
        names = {m.get("name") for m in json.loads(conn.getresponse().read()).get("models", [])}
    finally:
        conn.close()
    return model in names or (":" not in model and model + ":latest" in names)


def _tidy(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", " ", str(text), flags=re.S)
    text = " ".join(text.split())
    if len(text) > _MAX_ANSWER:
        cut = text[:_MAX_ANSWER]
        end = cut.rfind(". ")
        text = cut[: end + 1] if end > 200 else cut
    return text


def _save_last(question: str, answer: str) -> None:
    try:
        p = _last_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(
            json.dumps({"question": question, "answer": answer, "time": time.time()}),
            encoding="utf-8",
        )
        os.replace(tmp, p)
    except OSError:
        pass


class _Cancelled(Exception):
    pass


def _cancel() -> bool:
    """Ask the running job to stop. The job notices within about a second."""
    with _lock:
        if not _state["busy"]:
            return False
        _state["cancelled"] = True
    return True


def _is_cancelled() -> bool:
    with _lock:
        return bool(_state["cancelled"])


def _parse_response(buf: bytes, closed: bool):
    """(status, body) once the whole HTTP response is in, else None."""
    head, sep, body = buf.partition(b"\r\n\r\n")
    if not sep:
        return None
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    if "chunked" in headers.get("transfer-encoding", "").lower():
        out, rest = b"", body
        while True:
            size_line, found, rest = rest.partition(b"\r\n")
            if not found:
                return None
            size = int(size_line.split(b";")[0].strip() or b"0", 16)
            if size == 0:
                return status, out
            if len(rest) < size + 2:
                return None
            out += rest[:size]
            rest = rest[size + 2:]
    if "content-length" in headers:
        length = int(headers["content-length"])
        return (status, body[:length]) if len(body) >= length else None
    return (status, body) if closed else None


def _post(path: str, body: bytes):
    """POST to the local Ollama, waiting in one-second slices so a cancel is
    noticed quickly on any operating system. Returns (status, body bytes)."""
    if _is_cancelled():
        raise _Cancelled()
    sock = socket.create_connection((_HOST, _PORT), timeout=10)
    try:
        sock.settimeout(1.0)
        request = (
            "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
            "Content-Length: %d\r\nConnection: close\r\nAccept-Encoding: identity\r\n\r\n"
            % (path, _HOST, _PORT, len(body))
        ).encode("ascii") + body
        sock.sendall(request)
        buf, closed = b"", False
        deadline = time.monotonic() + _TIMEOUT
        while True:
            if _is_cancelled():
                raise _Cancelled()
            if time.monotonic() > deadline:
                raise TimeoutError("the big model took too long")
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            if chunk:
                buf += chunk
            else:
                closed = True
            parsed = _parse_response(buf, closed)
            if parsed is not None:
                return parsed
            if closed:
                raise ConnectionError("connection closed early")
    finally:
        sock.close()  # closing it tells Ollama to stop generating


def _fail(message: str) -> ToolResult:
    return ToolResult(tool_name="deep_think", content=message, success=False)


def _ok(data: dict) -> ToolResult:
    return ToolResult(tool_name="deep_think", content=json.dumps(data), success=True)


@ToolRegistry.register("deep_think")
class DeepThinkTool(BaseTool):
    """Ask one slow question to a bigger local model."""

    tool_id = "deep_think"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="deep_think",
            description=(
                "Ask a bigger local model one question in the background. "
                "Only the voice command router may start or cancel it."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(_ACTIONS)},
                    "question": {"type": "string"},
                },
                "required": ["action"],
            },
            category="system",
            required_capabilities=[],
            timeout_seconds=900.0,
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action") or "").strip().lower()
        if action not in _ACTIONS:
            return _fail("BAD_REQUEST: action")
        if action in ("ask", "cancel") and params.get("_router_key") != ROUTER_KEY:
            return _fail("DENIED: only the voice router may do this")
        try:
            if action == "status":
                model = _model()
                try:
                    installed = _installed(model)
                except Exception:
                    installed = False
                return _ok({"busy": bool(_state["busy"]), "installed": installed, "model": model})
            if action == "last":
                data = json.loads(_last_path().read_text(encoding="utf-8"))
                if not (isinstance(data.get("question"), str) and isinstance(data.get("answer"), str)):
                    return _fail("NOT_FOUND")
                return _ok({"question": data["question"], "answer": data["answer"]})
            if action == "cancel":
                return _ok({"cancelled": _cancel()})
            return self._ask(params)
        except FileNotFoundError:
            return _fail("NOT_FOUND")
        except Exception as exc:
            return _fail("UNAVAILABLE: %s" % type(exc).__name__)

    def _ask(self, params: dict) -> ToolResult:
        question = " ".join(str(params.get("question") or "").split())
        if len(question.split()) < 2:
            return _fail("BAD_REQUEST: question")
        if len(question) > _MAX_QUESTION:
            return _fail("TOO_LONG")
        with _lock:
            if _state["busy"]:
                return _fail("BUSY")
            _state["busy"] = True
            _state["cancelled"] = False
        model = _model()
        try:
            if not _installed(model):
                return _fail("NO_MODEL: %s" % model)
            body = json.dumps({
                "model": model,
                "stream": False,
                "think": False,
                "keep_alive": "60s",
                "options": {
                    "num_thread": _threads(),
                    "num_ctx": 2048,
                    "num_predict": 260,
                    "temperature": 0.3,
                },
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": question},
                ],
            })
            try:
                status, raw = _post("/api/chat", body.encode("utf-8"))
            except _Cancelled:
                return _fail("CANCELLED")
            if status == 404:
                return _fail("NO_MODEL: %s" % model)
            if status != 200:
                return _fail("UNAVAILABLE: HTTP %d" % status)
            text = _tidy(json.loads(raw)["message"]["content"])
            if not text:
                return _fail("EMPTY")
            _save_last(question, text)
            return _ok({"answer": text, "model": model})
        finally:
            with _lock:
                _state["busy"] = False
                _state["cancelled"] = False
