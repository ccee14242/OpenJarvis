"""Optional spoken replies for the local server.

Off unless JARVIS_SPEAK_REPLIES is truthy. When on, every successful chat reply
for a loopback client is read aloud with the same voice ``jarvis listen`` uses,
in a background thread, so the text is never delayed. A new chat request (or
"stop talking") interrupts speech in progress. Send the header
X-Jarvis-No-Speak: 1 to keep a request silent.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading

log = logging.getLogger("openjarvis.server.speaker")

CHAT_PATH = "/v1/chat/completions"
NO_SPEAK_HEADER = b"x-jarvis-no-speak"
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})
_MAX_CAPTURE = 262144
_SPEAKER = None


def _truthy(value) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def extract_reply_text(body: bytes, content_type: str = "") -> str:
    """Return the assistant text from a streamed (SSE) or plain JSON reply."""
    try:
        s = body.decode("utf-8", "replace")
    except Exception:
        return ""
    if "event-stream" in (content_type or "").lower() or s.lstrip().startswith("data:"):
        parts = []
        for line in s.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            for choice in obj.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if isinstance(piece, str):
                    parts.append(piece)
        return "".join(parts).strip()
    try:
        obj = json.loads(s)
    except ValueError:
        return ""
    for choice in obj.get("choices") or []:
        content = (choice.get("message") or {}).get("content")
        if isinstance(content, str):
            return content.strip()
    return ""


def split_sentences(text: str, max_chars: int = 240) -> list:
    pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text or "") if p.strip()]
    out = []
    for piece in pieces:
        while len(piece) > max_chars:
            cut = piece.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            out.append(piece)
    return out


_BREAK_WORDS = frozenset(
    "and which that to by using with where when because while for into".split()
)


def _split_middle(text: str, max_words: int) -> list:
    words = text.split()
    if len(words) <= max_words + 2:
        return [text]
    mid = len(words) / 2.0
    best = None
    for i in range(4, len(words) - 3):
        if words[i].lower().strip(",;:") in _BREAK_WORDS:
            if best is None or abs(i - mid) < abs(best - mid):
                best = i
    if best is None:
        return [text]
    left = " ".join(words[:best])
    right = " ".join(words[best:])
    return _split_middle(left, max_words) + _split_middle(right, max_words)


def _chunk_one(sentence: str, max_words: int) -> list:
    if max_words <= 0 or len(sentence.split()) <= max_words:
        return [sentence]
    clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sentence) if c.strip()]
    chunks = []
    cur = ""
    for clause in clauses:
        cand = (cur + " " + clause).strip() if cur else clause
        if cur and len(cand.split()) > max_words and len(cur.split()) >= 4:
            chunks.append(cur)
            cur = clause
        else:
            cur = cand
    if cur:
        if chunks and len(cur.split()) < 3:
            chunks[-1] = chunks[-1] + " " + cur
        else:
            chunks.append(cur)
    out = []
    for chunk in chunks or [sentence]:
        out.extend(_split_middle(chunk, max_words))
    return out


def chunk_for_speech(sentences: list, max_words: int = 14) -> list:
    """Break long sentences into shorter pieces so the next piece is ready in time."""
    out = []
    for sentence in sentences:
        out.extend(_chunk_one(sentence, max_words))
    return out


def _stop_playback() -> None:
    try:
        import sounddevice as sd

        sd.stop()
    except Exception:
        pass


class Speaker:
    """Speaks text one sentence at a time; a newer request cancels an older one."""

    def __init__(self, synth, play, prepare=None, stop=None):
        self._synth = synth
        self._play = play
        self._prepare = prepare or (lambda t: t)
        self._stop = stop or _stop_playback
        self._lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._play_lock = threading.Lock()
        self._gen = 0
        self._suppress = False
        self._failures = 0
        self._thread = None

    def cancel(self) -> None:
        with self._lock:
            self._gen += 1
        try:
            self._stop()
        except Exception:
            pass

    def suppress_next(self) -> None:
        with self._lock:
            self._suppress = True

    def speak(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            if self._suppress:
                self._suppress = False
                return
            if self._failures >= 3:
                return
            self._gen += 1
            gen = self._gen
        try:
            prepared = self._prepare(text)
        except Exception:
            prepared = text
        sentences = split_sentences(prepared)
        try:
            limit = int(os.environ.get("JARVIS_SPEAK_CHUNK_WORDS", "14"))
        except ValueError:
            limit = 14
        sentences = chunk_for_speech(sentences, limit)
        if not sentences:
            return
        thread = threading.Thread(
            target=self._run, args=(gen, sentences), name="jarvis-speaker", daemon=True
        )
        self._thread = thread
        thread.start()

    def join(self, timeout: float = 5.0) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def warm_up(self, sentence: str = "Yes, sir?") -> None:
        with self._synth_lock:
            try:
                self._synth(sentence)
            except Exception:
                log.info("voice warm-up skipped", exc_info=True)

    def _current(self, gen: int) -> bool:
        with self._lock:
            return gen == self._gen

    def _run(self, gen: int, sentences: list) -> None:
        """Make sentence N+1 in the background while sentence N plays."""
        import queue as _queue

        ready = _queue.Queue(maxsize=1)
        halt = threading.Event()
        done = object()
        failed = object()

        def put(item) -> bool:
            while not halt.is_set() and self._current(gen):
                try:
                    ready.put(item, timeout=0.2)
                    return True
                except _queue.Full:
                    continue
            return False

        def produce() -> None:
            for sentence in sentences:
                if halt.is_set() or not self._current(gen):
                    return
                try:
                    with self._synth_lock:
                        if halt.is_set() or not self._current(gen):
                            return
                        item = self._synth(sentence)
                except Exception:
                    log.warning("could not speak a sentence", exc_info=True)
                    put(failed)
                    return
                if not put(item):
                    return
            put(done)

        threading.Thread(
            target=produce, name="jarvis-speaker-synth", daemon=True
        ).start()
        try:
            while True:
                try:
                    item = ready.get(timeout=0.2)
                except _queue.Empty:
                    if not self._current(gen):
                        return
                    continue
                if item is failed:
                    self._failures += 1
                    return
                if item is done:
                    return
                if not self._current(gen):
                    return
                audio, rate = item
                try:
                    with self._play_lock:
                        if not self._current(gen):
                            return
                        self._play(audio, rate)
                    self._failures = 0
                except Exception:
                    self._failures += 1
                    log.warning("could not play a sentence", exc_info=True)
                    return
        finally:
            halt.set()


class SpeakReplyMiddleware:
    """ASGI tap: reads finished chat replies for loopback clients and speaks them."""

    def __init__(self, app, speaker):
        self.app = app
        self.speaker = speaker

    def _wanted(self, scope) -> bool:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            return False
        if scope.get("path") != CHAT_PATH:
            return False
        client = scope.get("client")
        if not client or client[0] not in _LOOPBACK:
            return False
        for key, _value in scope.get("headers") or []:
            if bytes(key).lower() == NO_SPEAK_HEADER:
                return False
        return True

    async def __call__(self, scope, receive, send):
        if not self._wanted(scope):
            await self.app(scope, receive, send)
            return
        try:
            self.speaker.cancel()
        except Exception:
            pass
        state = {"status": 200, "ctype": "", "buf": bytearray()}

        async def tap(message):
            kind = message.get("type")
            if kind == "http.response.start":
                state["status"] = message.get("status", 200)
                for key, value in message.get("headers") or []:
                    if bytes(key).lower() == b"content-type":
                        state["ctype"] = bytes(value).decode("latin-1")
            elif kind == "http.response.body":
                chunk = message.get("body") or b""
                room = _MAX_CAPTURE - len(state["buf"])
                if room > 0:
                    state["buf"].extend(chunk[:room])
            await send(message)
            if kind == "http.response.body" and not message.get("more_body", False):
                self._finish(state)

        await self.app(scope, receive, tap)

    def _finish(self, state) -> None:
        if state["status"] != 200:
            return
        try:
            text = extract_reply_text(bytes(state["buf"]), state["ctype"])
            if text:
                self.speaker.speak(text)
        except Exception:
            log.debug("could not speak reply", exc_info=True)


def get_speaker():
    return _SPEAKER


def silence_now() -> None:
    """Stop talking now and keep the very next reply silent (the 'stop' reply)."""
    sp = _SPEAKER
    if sp is not None:
        sp.cancel()
        sp.suppress_next()


def _build_backend_speaker() -> Speaker:
    from openjarvis.cli._voice_chat import VoiceSession
    from openjarvis.command_router import _speech_clean, _truncate_for_voice
    from openjarvis.core.config import load_config
    from openjarvis.speech.voice_io import play_wav

    session = VoiceSession(load_config())

    class _Quiet:
        def print(self, *args, **kwargs):
            log.debug("voice: %s", " ".join(str(a) for a in args))

    quiet = _Quiet()
    try:
        max_sentences = max(1, int(os.environ.get("JARVIS_SPEAK_SENTENCES", "2")))
    except ValueError:
        max_sentences = 2

    def synth(sentence):
        backend = session.get_tts_backend()
        if backend is None:
            raise RuntimeError("no text-to-speech backend available")
        voice_id, speed = session.voice_for_backend(backend, quiet)
        kwargs = {"output_format": "wav", "speed": speed}
        if voice_id:
            kwargs["voice_id"] = voice_id
        try:
            result = backend.synthesize(sentence, **kwargs)
        except Exception:
            session.discard_tts_backend()
            raise
        return result.audio, result.sample_rate

    def play(audio, rate):
        if audio:
            play_wav(audio, sample_rate=rate)

    def prepare(text):
        return _truncate_for_voice(_speech_clean(text), max_sentences=max_sentences)

    return Speaker(synth=synth, play=play, prepare=prepare)


def install_speaker(app) -> bool:
    """Add spoken replies to the app when JARVIS_SPEAK_REPLIES is on."""
    global _SPEAKER
    if not _truthy(os.environ.get("JARVIS_SPEAK_REPLIES")):
        return False
    try:
        speaker = _build_backend_speaker()
    except Exception:
        log.warning("spoken replies unavailable", exc_info=True)
        return False
    _SPEAKER = speaker
    app.add_middleware(SpeakReplyMiddleware, speaker=speaker)
    threading.Thread(target=speaker.warm_up, name="jarvis-voice-warmup", daemon=True).start()
    return True
