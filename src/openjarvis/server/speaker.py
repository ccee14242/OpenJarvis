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


class _GaplessPlayer:
    """One audio stream kept open between pieces, so clips run on with no device-open gap.

    While a clip is playing, only the thread that writes to the stream ever aborts it;
    other threads just flag the cancel, so the audio library is never used from two
    threads at once.
    """

    IDLE_CLOSE = 2.0
    BLOCK_SECONDS = 0.05

    def __init__(self):
        self._lock = threading.Lock()
        self._stream = None
        self._key = None
        self._epoch = 0
        self._writing = False
        self._last = 0.0

    def _close_locked(self, abort: bool = False) -> None:
        s = self._stream
        self._stream = None
        self._key = None
        if s is None:
            return
        try:
            (s.abort if abort else s.stop)()
        except Exception:
            pass
        try:
            s.close()
        except Exception:
            pass

    def _close_if_idle(self, stamp: float) -> None:
        with self._lock:
            if self._writing or self._last != stamp:
                return
            self._close_locked()

    def abort(self) -> None:
        with self._lock:
            self._epoch += 1
            if not self._writing:
                self._close_locked(abort=True)

    def play(self, audio: bytes, rate: int) -> None:
        import io as _io

        import sounddevice as sd
        import soundfile as sf

        data, sr = sf.read(_io.BytesIO(audio), dtype="float32", always_2d=True)
        with self._lock:
            epoch = self._epoch
            key = (int(sr), int(data.shape[1]))
            if self._stream is not None and self._key != key:
                self._close_locked()
            if self._stream is None:
                stream = sd.OutputStream(
                    samplerate=int(sr), channels=int(data.shape[1]), dtype="float32"
                )
                stream.start()
                self._stream, self._key = stream, key
            stream = self._stream
            self._writing = True
            self._last = _mono()
        block = max(1, int(int(sr) * self.BLOCK_SECONDS))
        cancelled = False
        error = None
        try:
            for i in range(0, len(data), block):
                with self._lock:
                    if epoch != self._epoch:
                        cancelled = True
                        break
                stream.write(data[i : i + block])
        except Exception as exc:
            with self._lock:
                cancelled = epoch != self._epoch
            if not cancelled:
                error = exc
        stamp = None
        with self._lock:
            self._writing = False
            if cancelled or epoch != self._epoch or error is not None:
                self._close_locked(abort=True)
            else:
                stamp = self._last = _mono()
        if error is not None:
            raise error
        if stamp is not None:
            timer = threading.Timer(self.IDLE_CLOSE, self._close_if_idle, args=(stamp,))
            timer.daemon = True
            timer.start()

_GAPLESS = _GaplessPlayer()


def _play_gapless(audio, rate) -> None:
    if os.environ.get("JARVIS_GAPLESS", "1") != "0":
        try:
            _GAPLESS.play(audio, rate)
            return
        except Exception:
            log.debug("gapless playback failed; using the normal player", exc_info=True)
    from openjarvis.speech.voice_io import play_wav

    play_wav(audio, sample_rate=rate)


def _stop_playback() -> None:
    try:
        _GAPLESS.abort()
    except Exception:
        pass
    try:
        import sounddevice as sd

        sd.stop()
    except Exception:
        pass


_T0 = [0.0]


def _tlog(event: str) -> None:
    """Opt-in timing line for tuning spoken replies (seconds and word counts only)."""
    try:
        home = os.path.join(os.path.expanduser("~"), ".openjarvis")
        if not os.path.exists(os.path.join(home, "timing.on")):
            return
        import time as _t

        with open(os.path.join(home, "timing.log"), "a", encoding="utf-8") as fh:
            fh.write("speaker +%.2fs %s\n" % (_t.monotonic() - _T0[0], event))
    except Exception:
        pass


def _tlog_start() -> None:
    import time as _t

    _T0[0] = _t.monotonic()
    _tlog("request")


def _wav_seconds(audio) -> float:
    try:
        import io as _io
        import wave as _w

        with _w.open(_io.BytesIO(audio), "rb") as r:
            return r.getnframes() / float(r.getframerate())
    except Exception:
        return 0.0


def _mono() -> float:
    import time as _t

    return _t.monotonic()


_PIECE_END = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_END = re.compile(r"[,;:](?=\s)")


def _sse_piece(line: bytes) -> str:
    """Text carried by one complete SSE line, or an empty string."""
    s = line.decode("utf-8", "replace").strip()
    if not s.startswith("data:"):
        return ""
    data = s[5:].strip()
    if not data or data == "[DONE]":
        return ""
    try:
        obj = json.loads(data)
    except ValueError:
        return ""
    out = []
    for choice in obj.get("choices") or []:
        piece = (choice.get("delta") or {}).get("content")
        if isinstance(piece, str):
            out.append(piece)
    return "".join(out)


def _next_piece(rest: str, final: bool, first: bool = False, early: int = 0, hungry: bool = False):
    """Next speakable piece of a growing reply: (piece, characters used, ends sentence)."""
    m = _PIECE_END.search(rest)
    if m:
        return rest[: m.start()], m.end(), True
    if final:
        if rest.strip():
            return rest, len(rest), True
        return None
    if hungry:
        best = None
        for cm in _CLAUSE_END.finditer(rest):
            if len(rest[: cm.end()].split()) >= 4:
                best = cm
        if best is not None:
            end = best.end()
            while end < len(rest) and rest[end].isspace():
                end += 1
            return rest[: best.end()], end, False
        spans = list(re.finditer(r"\S+", rest))
        cut = None
        for i in range(5, len(spans) - 1):
            if spans[i].group().lower().strip(",;:.!?") in _BREAK_WORDS:
                cut = spans[i].start()
        if cut:
            return rest[:cut], cut, False
    if first and early > 0:
        spans = list(re.finditer(r"\S+", rest))
        if len(spans) >= early:
            for cm in _CLAUSE_END.finditer(rest):
                if len(rest[: cm.end()].split()) >= max(3, early // 2):
                    end = cm.end()
                    while end < len(rest) and rest[end].isspace():
                        end += 1
                    return rest[: cm.end()], end, False
            for i in range(early, len(spans) - 1):
                if spans[i].group().lower().strip(",;:.!?") in _BREAK_WORDS:
                    return rest[: spans[i].start()], spans[i].start(), False
    if early > 0 and len(rest.split()) >= 14:
        for cm in _CLAUSE_END.finditer(rest):
            if len(rest[: cm.end()].split()) >= 6:
                end = cm.end()
                while end < len(rest) and rest[end].isspace():
                    end += 1
                return rest[: cm.end()], end, False
    return None


class _Feed:
    """Sentences for a reply that is still being written."""

    def __init__(self, speaker, gen):
        import queue as _q

        self._q = _q.Queue()
        self._speaker = speaker
        self._gen = gen

    def add(self, sentences) -> None:
        sentences = list(sentences)
        with self._speaker._lock:
            self._speaker._unplayed += len(sentences)
        for s in sentences:
            self._q.put(s)

    def close(self) -> None:
        self._q.put(None)

    def __iter__(self):
        import queue as _q

        idle = 0.0
        while True:
            try:
                item = self._q.get(timeout=0.2)
            except _q.Empty:
                idle += 0.2
                if idle > 120 or not self._speaker._current(self._gen):
                    return
                continue
            if item is None:
                return
            idle = 0.0
            yield item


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
        self._unplayed = 0
        self._play_until = 0.0

    def cancel(self) -> None:
        with self._lock:
            self._gen += 1
            self._unplayed = 0
            self._play_until = 0.0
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

    def open_stream(self):
        """Start speaking a reply that is still being written; returns a feed or None."""
        with self._lock:
            if self._suppress:
                self._suppress = False
                return None
            if self._failures >= 3:
                return None
            self._gen += 1
            gen = self._gen
            self._unplayed = 0
            self._play_until = 0.0
        feed = _Feed(self, gen)
        thread = threading.Thread(
            target=self._run, args=(gen, feed), name="jarvis-speaker", daemon=True
        )
        self._thread = thread
        thread.start()
        return feed

    def starving(self, margin: float = 0.8) -> bool:
        """True when everything queued has played (or nearly) and nothing else is waiting."""
        with self._lock:
            return self._unplayed <= 0 and _mono() >= self._play_until - margin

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
                        _tlog("synth_start words=%d" % len(sentence.split()))
                        item = self._synth(sentence)
                        _tlog("synth_done")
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
                with self._lock:
                    self._unplayed = max(0, self._unplayed - 1)
                    self._play_until = _mono() + _wav_seconds(audio)
                try:
                    with self._play_lock:
                        if not self._current(gen):
                            return
                        _tlog("play_start")
                        self._play(audio, rate)
                        _tlog("play_done")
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
        _tlog_start()
        state = {
            "status": 200, "ctype": "", "buf": bytearray(), "stream": False,
            "raw": bytearray(), "text": "", "emitted": 0, "count": 0,
            "feed": None, "off": False, "capped": False,
        }

        async def tap(message):
            kind = message.get("type")
            if kind == "http.response.start":
                state["status"] = message.get("status", 200)
                for key, value in message.get("headers") or []:
                    if bytes(key).lower() == b"content-type":
                        state["ctype"] = bytes(value).decode("latin-1")
                        state["stream"] = (
                            "event-stream" in state["ctype"].lower()
                            and os.environ.get("JARVIS_SPEAK_STREAM", "1") != "0"
                        )
            elif kind == "http.response.body":
                chunk = message.get("body") or b""
                if not state.get("seen"):
                    state["seen"] = True
                    _tlog("first_chunk")
                room = _MAX_CAPTURE - len(state["buf"])
                if room > 0:
                    state["buf"].extend(chunk[:room])
                if state["stream"] and state["status"] == 200 and not state["off"]:
                    try:
                        self._stream_chunk(state, chunk)
                    except Exception:
                        state["off"] = True
                        log.debug("could not stream speech", exc_info=True)
            await send(message)
            if kind == "http.response.body" and not message.get("more_body", False):
                self._finish(state)

        await self.app(scope, receive, tap)

    def _stream_emit(self, state, final: bool) -> None:
        speaker = self.speaker
        try:
            cap = max(1, int(getattr(speaker, "max_sentences", 2) or 2))
        except (TypeError, ValueError):
            cap = 2
        try:
            limit = int(os.environ.get("JARVIS_SPEAK_CHUNK_WORDS", "14"))
        except ValueError:
            limit = 14
        try:
            early = int(os.environ.get("JARVIS_SPEAK_FIRST_WORDS", "8"))
        except ValueError:
            early = 8
        while not state["off"] and not state["capped"]:
            rest = state["text"][state["emitted"]:]
            hungry = (
                not final
                and state["feed"] is not None
                and os.environ.get("JARVIS_SPEAK_ADAPTIVE", "1") != "0"
                and speaker.starving()
            )
            found = _next_piece(rest, final, state["emitted"] == 0, early, hungry)
            if found is None:
                break
            piece, used, ends = found
            state["emitted"] += used
            piece = piece.strip()
            if not piece:
                continue
            if state["feed"] is None:
                state["feed"] = speaker.open_stream()
                if state["feed"] is None:
                    state["off"] = True
                    break
            try:
                prepared = speaker._prepare(piece)
            except Exception:
                prepared = piece
            sentences = chunk_for_speech(split_sentences(prepared), limit)
            if sentences:
                _tlog("piece words=%d chunks=%d ends=%s" % (len(piece.split()), len(sentences), ends))
                state["feed"].add(sentences)
            if ends:
                state["count"] += 1
                if state["count"] >= cap:
                    state["capped"] = True
                    state["feed"].close()

    def _stream_chunk(self, state, chunk: bytes) -> None:
        buf = state["raw"]
        buf.extend(chunk)
        while True:
            nl = buf.find(b"\n")
            if nl < 0:
                break
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            piece = _sse_piece(line)
            if piece:
                state["text"] += piece
        self._stream_emit(state, False)

    def _stream_finish(self, state) -> bool:
        feed = state["feed"]
        if state["off"] or state["status"] != 200:
            if feed is not None:
                feed.close()
            return True
        if state["raw"]:
            piece = _sse_piece(bytes(state["raw"]))
            if piece:
                state["text"] += piece
            state["raw"].clear()
        if not state["text"] and feed is None:
            return False
        self._stream_emit(state, True)
        if state["feed"] is not None:
            state["feed"].close()
        return True

    def _finish(self, state) -> None:
        _tlog("reply_done")
        if state.get("stream"):
            try:
                if self._stream_finish(state):
                    return
            except Exception:
                log.debug("could not finish streamed speech", exc_info=True)
                if state.get("feed") is not None:
                    return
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


def _reshape_wav(data: bytes, pitch: float, normalize: bool):
    """Optionally even out loudness and lower the pitch (by a lower playback rate)."""
    import array
    import io as _io
    import wave as _wave

    with _wave.open(_io.BytesIO(data), "rb") as r:
        prm = r.getparams()
        frames = r.readframes(r.getnframes())
    if normalize and prm.sampwidth == 2 and frames:
        a = array.array("h")
        a.frombytes(frames)
        peak = max(1, max(abs(x) for x in a))
        gain = 0.95 * 32767 / peak
        a = array.array("h", (max(-32768, min(32767, int(x * gain))) for x in a))
        frames = a.tobytes()
    rate = int(prm.framerate * pitch)
    out = _io.BytesIO()
    with _wave.open(out, "wb") as w:
        w.setnchannels(prm.nchannels)
        w.setsampwidth(prm.sampwidth)
        w.setframerate(rate)
        w.writeframes(frames)
    return out.getvalue(), rate


def _build_piper_speaker() -> Speaker:
    """Fast offline voice (Piper); used only when JARVIS_TTS=piper."""
    import io
    import wave

    from openjarvis.command_router import _speech_clean, _truncate_for_voice
    from openjarvis.speech.voice_io import play_wav

    try:
        from piper_tts import PiperVoice
    except ImportError:
        from piper import PiperVoice

    default = os.path.join(
        os.path.expanduser("~"), ".openjarvis", "voices", "en_GB-alan-medium.onnx"
    )
    path = os.environ.get("JARVIS_PIPER_VOICE") or default
    if not os.path.isfile(path):
        raise FileNotFoundError("piper voice file not found: " + path)
    try:
        max_sentences = max(1, int(os.environ.get("JARVIS_SPEAK_SENTENCES", "2")))
    except ValueError:
        max_sentences = 2
    holder = {}
    try:
        pitch = min(1.3, max(0.7, float(os.environ.get("JARVIS_PIPER_PITCH", "1.0"))))
    except ValueError:
        pitch = 1.0
    normalize = os.environ.get("JARVIS_PIPER_NORMALIZE", "1").strip() != "0"
    cfg_cls = None
    for _mod in ("piper_tts", "piper"):
        try:
            cfg_cls = getattr(__import__(_mod, fromlist=["SynthesisConfig"]), "SynthesisConfig")
            break
        except Exception:
            continue

    def load():
        if "voice" not in holder:
            holder["voice"] = PiperVoice.load(path)
        return holder["voice"]

    def synth(sentence):
        voice = load()
        kwargs = {}
        if abs(pitch - 1.0) > 1e-6 and cfg_cls is not None:
            try:
                kwargs["syn_config"] = cfg_cls(length_scale=pitch)
            except Exception:
                kwargs = {}
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if hasattr(voice, "synthesize_wav"):
                try:
                    voice.synthesize_wav(sentence, wf, **kwargs)
                except TypeError:
                    voice.synthesize_wav(sentence, wf)
            else:
                voice.synthesize(sentence, wf)
        rate = getattr(getattr(voice, "config", None), "sample_rate", 22050)
        data = buf.getvalue()
        if normalize or abs(pitch - 1.0) > 1e-6:
            data, rate = _reshape_wav(data, pitch, normalize)
        return data, rate

    def play(audio, rate):
        if audio:
            _play_gapless(audio, rate)

    def prepare(text):
        return _truncate_for_voice(_speech_clean(text), max_sentences=max_sentences)

    speaker = Speaker(synth=synth, play=play, prepare=prepare)
    speaker.max_sentences = max_sentences
    return speaker


def _build_backend_speaker() -> Speaker:
    if os.environ.get("JARVIS_TTS", "").strip().lower() == "piper":
        try:
            return _build_piper_speaker()
        except Exception:
            log.warning("piper voice unavailable; using the default voice", exc_info=True)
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
            _play_gapless(audio, rate)

    def prepare(text):
        return _truncate_for_voice(_speech_clean(text), max_sentences=max_sentences)

    speaker = Speaker(synth=synth, play=play, prepare=prepare)
    speaker.max_sentences = max_sentences
    return speaker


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
