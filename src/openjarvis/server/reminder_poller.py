"""Raise a Windows notification when a reminder comes due.

`jarvis listen` speaks due reminders, but nothing reads them while only the
server is running. This poller checks the same reminders file every few
seconds, shows a native toast for each due item and removes it, using the
same due_reminders / remove_reminders helpers as the voice loop.

Off with JARVIS_NO_APP_REMINDERS=1 (for example while `jarvis listen` is
running: whichever process reads a reminder first is the one that delivers it).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, Optional

logger = logging.getLogger("openjarvis.server.reminders")

POLL_SECONDS = 5.0
LATE_SECONDS = 90
RETRY_SECONDS = 60.0
_MAX_TOAST_CHARS = 250

# The text arrives in an environment variable and is XML-escaped here, so it is
# never spliced into the command line or the toast markup unescaped.
_TOAST_PS = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$t = [System.Security.SecurityElement]::Escape($env:JARVIS_TOAST_TEXT)
$doc = New-Object Windows.Data.Xml.Dom.XmlDocument
$doc.LoadXml('<toast><visual><binding template="ToastGeneric"><text>Jarvis</text><text>' + $t + '</text></binding></visual></toast>')
$toast = [Windows.UI.Notifications.ToastNotification]::new($doc)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe').Show($toast)
"""


def show_toast(text: str) -> bool:
    """Show a Windows toast. True if PowerShell reported success."""
    if sys.platform != "win32":
        return False
    env = dict(os.environ)
    env["JARVIS_TOAST_TEXT"] = text[:_MAX_TOAST_CHARS]
    try:
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _TOAST_PS],
            env=env,
            capture_output=True,
            timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        logger.debug("Toast failed to launch", exc_info=True)
        return False
    return proc.returncode == 0


def reminder_text(reminder: dict, late_seconds: float) -> str:
    text = reminder["message"]
    if reminder.get("kind") != "timer":
        text = f"Reminder, sir: {text}"
    if late_seconds > LATE_SECONDS:
        text = text.rstrip(" .!?") + ". Sorry, that one is running late."
    return text[:_MAX_TOAST_CHARS]


def _speak_reminder(text: str) -> None:
    """Say a due reminder aloud through the server's voice, if it is on."""
    if os.environ.get("JARVIS_SPEAK_REMINDERS", "1") == "0":
        return
    try:
        from openjarvis.server.speaker import get_speaker

        speaker = get_speaker()
        if speaker is not None:
            speaker.speak(text)
    except Exception:
        logger.debug("Could not speak a reminder", exc_info=True)


class ReminderPoller:
    def __init__(
        self,
        notify: Callable[[str], bool] = show_toast,
        interval: float = POLL_SECONDS,
    ) -> None:
        self._notify = notify
        self._interval = interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._retry_at: Dict[str, float] = {}
        self._spoken: set = set()

    def start(self) -> bool:
        if os.environ.get("JARVIS_NO_APP_REMINDERS") == "1":
            return False
        if sys.platform != "win32":
            return False
        if self._thread is not None:
            return True
        self._thread = threading.Thread(
            target=self._run, name="reminder-poller", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.tick()
            except Exception:
                logger.debug("Reminder poll failed", exc_info=True)

    def tick(self, now: Optional[float] = None) -> int:
        """Deliver everything due. Returns how many were delivered."""
        from openjarvis.tools.set_reminder import due_reminders, remove_reminders

        wall = time.time() if now is None else now
        mono = time.monotonic()
        delivered = []
        for r in due_reminders(wall):
            if self._retry_at.get(r["id"], 0.0) > mono:
                continue
            late = wall - float(r["due"])
            text = reminder_text(r, late)
            if r["id"] not in self._spoken:
                self._spoken.add(r["id"])
                _speak_reminder(text)
            if self._notify(text):
                delivered.append(r["id"])
                self._retry_at.pop(r["id"], None)
                self._spoken.discard(r["id"])
            else:
                self._retry_at[r["id"]] = mono + RETRY_SECONDS
                logger.warning("Could not show a toast for a due reminder; retrying")
        if delivered:
            remove_reminders(delivered)
        return len(delivered)