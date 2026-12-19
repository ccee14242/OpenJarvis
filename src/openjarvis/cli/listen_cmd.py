"""jarvis listen -- always-on wake-word voice assistant.

Unlike jarvis chat --voice (push-to-talk: press Enter, then speak),
this command runs continuously: it listens for the wake word in the
background, and on each detection records one command, answers it, and
returns to listening -- no further input needed between exchanges.
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import click
from rich.console import Console

from openjarvis.cli._voice_chat import VOICE_EXIT, VoiceSession, record_voice, speak

import re as _re

from openjarvis.command_router import (  # noqa: F401  (re-exported)
    _BACKSLASH_CMD,
    _BRIEF_ASK,
    _CANCEL_REM,
    _CURRENCY,
    _GENERAL_SCREEN,
    _LATEX_FRAC,
    _LATEX_INLINE,
    _LATE_ECHO_SECS,
    _LEAD,
    _LIST_REM,
    _MD_BOLD_ITALIC,
    _MD_HEADER,
    _MIN_CONFIDENCE,
    _NO,
    _NUM_WORDS,
    _PENDING,
    _PLAIN_NUMBER,
    _PROTECTED_CLOSE,
    _QUESTION_LEADS,
    _REMIND_ANY,
    _REMIND_BARE,
    _REMIND_IN,
    _REMIND_TO_IN,
    _REMIND_WORDS,
    _ROUTE_IGNORE,
    _ROUTE_TOOLS,
    _ROUTE_VERBS,
    _SENTENCE_BOUNDARY,
    _SET_REM_BARE,
    _SET_REM_IN,
    _SET_REM_TO_IN,
    _TIMER,
    _UNIT_CANON,
    _UNIT_SECONDS,
    _WINDOW_SKIP_EXES,
    _YES,
    _brief_state_path,
    _brief_text,
    _is_general_screen_question,
    _is_junk_transcript,
    _is_low_confidence,
    _lower_question_lead,
    _normalize_numbers,
    _num2words,
    _open_windows_sentence,
    _parse_count,
    _parse_duration,
    _route_reminder_admin,
    _screen_ack,
    _screen_guess,
    _seconds_until_next_reminder,
    _short_question,
    _speech_clean,
    _truncate_for_voice,
    _try_confirm_cancel,
    _try_route_brief,
    _try_route_command,
    _try_route_reminder,
    _vision_caveat,
    _yes_no,
)


def _speak_due_reminders(console, voice_session) -> None:
    try:
        from openjarvis.tools.set_reminder import due_reminders, remove_reminders

        due = due_reminders()
    except Exception:
        return
    done = []
    for r in due:
        late = time.time() - float(r["due"])
        text = r["message"] if r.get("kind") == "timer" else f"Reminder, sir: {r['message']}"
        if late > 90:
            text = text.rstrip(" .!?") + ". Sorry, that one is running late."
        console.print(f"[bold cyan]Reminder due:[/bold cyan] {text}")
        try:
            speak(_speech_clean(text), console, voice_session)
        except Exception as exc:
            console.print(f"[yellow]Could not speak the reminder: {exc}[/yellow]")
        done.append(r["id"])
    try:
        remove_reminders(done)
    except Exception as exc:
        console.print(f"[yellow]Could not clear reminders: {exc}[/yellow]")


class _Jobs:
    """Runs one model call at a time on a background thread. The worker never
    speaks or prints: it queues its answer, and the main loop speaks it
    between wake-word listens, when the microphone stream is closed."""

    def __init__(self, system, wakeword) -> None:
        self._system = system
        self._wakeword = wakeword
        self._q = queue.Queue()
        self._thread = None
        self._vision = None

    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, question: str, image=None) -> None:
        started = time.monotonic()

        def run() -> None:
            item = {"question": question, "vision": image is not None}
            try:
                if image is not None:
                    if self._vision is None:
                        from openjarvis.system import SystemBuilder

                        self._vision = (
                            SystemBuilder().agent("native_openhands").model("gemma3:4b").build()
                        )
                    result = self._vision.ask(question, voice=True, images=[image])
                else:
                    result = self._system.ask(question, voice=True)
                item["content"] = result.get("content", "")
            except Exception as exc:
                item["error"] = str(exc)
            item["secs"] = time.monotonic() - started
            self._q.put(item)
            wake = getattr(self._wakeword, "interrupt", None)
            if wake is not None:
                try:
                    wake()
                except Exception:
                    pass

        self._thread = threading.Thread(target=run, name="jarvis-model", daemon=True)
        self._thread.start()

    def finished(self) -> list:
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out


def _speak_finished_answers(console, voice_session, jobs) -> None:
    for item in jobs.finished():
        console.print(f"[dim]timing: model answer took {item['secs']:.0f}s[/dim]")
        if item.get("error"):
            console.print(f"[red]Error: {item['error']}[/red]")
            text = (
                "I couldn't get the picture model's description, sir. You can ask again."
                if item.get("vision")
                else "Sorry, sir, I couldn't answer that."
            )
        else:
            raw_content = item.get("content", "")
            body = _truncate_for_voice(_speech_clean(raw_content))
            if item.get("vision") and body:
                body = _screen_guess(body)
            if not body:
                body = "I didn't come up with an answer, sir."
            text = body
            if item["secs"] > _LATE_ECHO_SECS:
                q = _lower_question_lead(_short_question(item["question"]))
                if q:
                    text = _speech_clean(f"You asked, {q}.") + " " + body
        console.print(f"[bold]Jarvis:[/bold] {text}")
        try:
            speak(text, console, voice_session)
        except Exception as exc:
            console.print(f"[yellow]Could not speak the answer: {exc}[/yellow]")


def _speak_morning_brief(console, voice_session, system) -> None:
    """Speak the brief once per day, on the first start. Never blocks startup
    on an error. JARVIS_NO_BRIEF=1 turns it off."""
    import os
    from datetime import date

    if os.environ.get("JARVIS_NO_BRIEF"):
        return
    try:
        today = date.today().isoformat()
        path = _brief_state_path()
        try:
            if path.read_text(encoding="utf-8").strip() == today:
                return
        except Exception:
            pass
        text = _brief_text(system)
        console.print(f"[bold]Jarvis:[/bold] {text}")
        speak(_speech_clean(text), console, voice_session)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(today, encoding="utf-8")
    except KeyboardInterrupt:
        return
    except Exception as exc:
        console.print(f"[yellow]Could not speak the brief: {exc}[/yellow]")


def _resolve_pending(console, voice_session) -> None:
    """Listen once for yes or no after a confirmation question. Anything but a
    clear yes leaves things as they were."""
    p = _PENDING.get("item")
    _PENDING["item"] = None
    if not p or time.monotonic() > p["expires"]:
        return
    console.print("[dim]Listening for yes or no...[/dim]")
    reply = record_voice(console, voice_session)
    answer = None
    if isinstance(reply, str) and reply and not _is_low_confidence(voice_session):
        answer = _yes_no(reply)
    if answer is True:
        try:
            text = p["run"]()
        except Exception:
            text = "I couldn't do that, sir."
    elif answer is False:
        text = "Understood, sir. I've left it alone."
    else:
        text = "I didn't catch a clear yes, so I've left it alone, sir."
    console.print(f"[bold]Jarvis:[/bold] {text}")
    try:
        speak(_speech_clean(text), console, voice_session)
    except Exception as exc:
        console.print(f"[yellow]Could not speak the reply: {exc}[/yellow]")


@click.command()
@click.option(
    "--wake-model",
    default=None,
    help="Override the configured wake-word model (default: config.speech.wakeword_model).",
)
def listen(wake_model: Optional[str]) -> None:
    """Continuously listen for the wake word, then handle one voice command."""
    from openjarvis.core.config import load_config
    from openjarvis.speech._discovery import get_wakeword_backend
    from openjarvis.system import SystemBuilder

    console = Console()
    config = load_config()

    wakeword = get_wakeword_backend(config, model_override=wake_model)
    if wakeword is None:
        console.print(
            "[red]No wake-word backend available.[/red] "
            "Check that openwakeword is installed and a microphone is "
            "connected (see `jarvis doctor`)."
        )
        raise SystemExit(1)

    try:
        system = SystemBuilder().build()
    except Exception as exc:
        console.print(f"[red]Could not start JarvisSystem: {exc}[/red]")
        raise SystemExit(1)

    # Built lazily on the first screen request. Every SystemBuilder().build()
    # registers its own audit logger on the shared event bus, so building a
    # second system at startup made every audit row appear twice.
    vision_system = None

    _SCREEN_KEYWORDS = ("screen", "on my display", "what do you see", "look at this")

    voice_session = VoiceSession(config)

    # Load the speech models now so the first spoken reply is not the slow
    # one (Kokoro's first synthesis took 25-75 s). The audio is discarded;
    # any failure is ignored and models then load lazily as before.
    _ack_audio = []
    console.print("[dim]Warming up the voice (first start can take a minute)...[/dim]")
    try:
        voice_session.get_stt_backend()
        _tts = voice_session.get_tts_backend()
        if _tts is not None:
            _vid, _spd = voice_session.voice_for_backend(_tts)
            _kw = {"output_format": "wav", "speed": _spd}
            if _vid:
                _kw["voice_id"] = _vid
            _res = _tts.synthesize("Yes, sir?", **_kw)
            if getattr(_res, "audio", None):
                _ack_audio.append((_res.audio, _res.sample_rate))
    except Exception as exc:
        console.print(f"[dim yellow]Voice warm-up skipped: {exc}[/dim yellow]")
    wake_phrase = (wake_model or config.speech.wakeword_model).replace("_", " ")

    console.print(f"[green]Listening for the wake word ({wake_phrase!r})...[/green]")
    console.print("[dim]Press Ctrl+C to stop.[/dim]")

    _speak_morning_brief(console, voice_session, system)
    jobs = _Jobs(system, wakeword)

    try:
        while True:
            _PENDING["item"] = None
            _speak_due_reminders(console, voice_session)
            _speak_finished_answers(console, voice_session, jobs)
            _wait = _seconds_until_next_reminder()
            try:
                heard = wakeword.listen(timeout=_wait)
            except KeyboardInterrupt:
                break
            if not heard:
                continue

            console.print("\n[bold cyan]Wake word detected.[/bold cyan]")
            import os as _os

            if _ack_audio and not _os.environ.get("JARVIS_NO_ACK"):
                try:
                    from openjarvis.speech.voice_io import play_wav as _play

                    _play(_ack_audio[0][0], sample_rate=_ack_audio[0][1])
                except Exception:
                    pass
            t_rec = time.perf_counter()
            text = record_voice(console, voice_session)
            console.print(f"[dim]timing: listen+transcribe {time.perf_counter() - t_rec:.1f}s[/dim]")
            _conf = getattr(voice_session, "last_confidence", None)
            if isinstance(text, str) and text and _conf is not None:
                console.print(f"[dim]confidence: {_conf:.2f}[/dim]")
            if text is VOICE_EXIT:
                break
            if not text:
                console.print(f"[green]Listening for the wake word ({wake_phrase!r})...[/green]")
                continue

            try:
                t_ask = time.perf_counter()
                _routed = _try_route_command(system, text)
                is_screen_request = _routed is None and any(
                    kw in text.lower() for kw in _SCREEN_KEYWORDS
                )
                if _routed is not None:
                    result = {"content": _routed}
                elif _is_general_screen_question(text):
                    result = {
                        "content": _open_windows_sentence()
                        or "I don't see any open windows besides my own terminal, sir."
                    }
                elif is_screen_request and jobs.busy():
                    result = {
                        "content": (
                            "I'm still working on your last question, sir. "
                            "Ask me about the screen once I'm done."
                        )
                    }
                elif is_screen_request:
                    try:
                        import base64 as _b64
                        from openjarvis.cli._screen import capture_screen_to_temp

                        _shot = capture_screen_to_temp()
                        with open(_shot, "rb") as _f:
                            _img_b64 = _b64.b64encode(_f.read()).decode("ascii")
                        jobs.start(text, image=_img_b64)
                        result = {"content": _screen_ack(_open_windows_sentence())}
                        _vc = result.get("content", "")
                        if _vc and not _vc.lower().startswith(("roughly", "it looks like", "i'm not certain", "checking the screen", "open windows")):
                            # Strip a leading honorific/name so it reads naturally after the
                            # caveat instead of colliding with it (e.g. "...it looks like sir, the...").
                            _vc_stripped = _vc
                            for _lead in ("sir, ", "Sir, "):
                                if _vc_stripped.startswith(_lead):
                                    _vc_stripped = _vc_stripped[len(_lead):]
                                    break
                            result["content"] = (
                                "Based on a rough look, sir -- "
                                + _vc_stripped[0].lower() + _vc_stripped[1:]
                            )
                    except Exception as exc:
                        console.print(f"[yellow]Screen capture failed: {exc}[/yellow]")
                        result = {
                            "content": (
                                "I couldn't check the screen just now -- "
                                "something went wrong on my end. Please try again."
                            )
                        }
                else:
                    if _is_junk_transcript(text) or _is_low_confidence(voice_session):
                        result = {
                            "content": "I didn't catch that, sir. Please say the whole command again."
                        }
                    elif jobs.busy():
                        result = {"content": "I'm still working on your last question, sir."}
                    else:
                        jobs.start(text)
                        result = {"content": "On it, sir."}
                console.print(f"[dim]timing: agent {time.perf_counter() - t_ask:.1f}s[/dim]")
                content = _speech_clean(result.get("content", ""))
                if _routed is None:
                    content = _truncate_for_voice(content)
            except Exception as exc:
                console.print(f"[red]Error: {exc}[/red]")
                console.print(f"[green]Listening for the wake word ({wake_phrase!r})...[/green]")
                continue

            console.print(f"[bold]Jarvis:[/bold] {content}")
            t_speak = time.perf_counter()
            speak(content, console, voice_session)
            console.print(f"[dim]timing: speak {time.perf_counter() - t_speak:.1f}s for {len(content)} chars[/dim]")
            _resolve_pending(console, voice_session)
            console.print(f"[green]Listening for the wake word ({wake_phrase!r})...[/green]")
    except KeyboardInterrupt:
        pass
    finally:
        wakeword.stop()
        console.print("\n[dim]Stopped listening.[/dim]")
        if hasattr(system, "close") and not jobs.busy():
            try:
                system.close()
            except Exception:
                pass


__all__ = ["listen"]
