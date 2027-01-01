"""Open allowed folders and documents, and take screenshots (Windows).

Security model: zero required capabilities; the boundary is in this file.
- Folders: only Downloads, Documents, Desktop, Pictures and Jarvis's own
  screenshots folder.
- Files: only inside those folders, and only plain document, image, audio and
  video types. Anything that can run code (.exe, .bat, .ps1, .lnk, scripts,
  installers, archives, web pages) is refused, including "name.pdf.exe".
- Screenshots: written only to ~/.openjarvis/screenshots (local, never synced).
Opening and screenshots need the secret only the voice router holds, and the
router asks for a spoken yes before it calls them. Searching only lists names.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

ROUTER_KEY = secrets.token_hex(16)
_ACTIONS = ("find_file", "open_folder", "open_file", "screenshot")
_FOLDERS = ("downloads", "documents", "desktop", "pictures", "screenshots")
_ALLOWED_EXT = frozenset({
    ".pdf", ".txt", ".md", ".rtf", ".csv", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx", ".odt", ".ods", ".odp", ".png", ".jpg", ".jpeg", ".gif",
    ".bmp", ".webp", ".mp3", ".wav", ".flac", ".m4a", ".mp4", ".mkv", ".avi",
    ".mov", ".webm",
})
_SKIP_DIRS = frozenset({"appdata", "node_modules", "__pycache__", "venv", ".venv", ".git"})
_MAX_DEPTH = 2
_MAX_SCAN = 5000
_MAX_MATCHES = 5
_KEEP_SHOTS = 100
_FOLDER_IDS = {
    "downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
}


def _screens_dir() -> Path:
    return Path.home() / ".openjarvis" / "screenshots"


def _known_folder(name: str) -> Path:
    """Where Windows really keeps a folder (OneDrive may redirect it)."""
    home = Path.home()
    candidates = []
    if sys.platform == "win32" and name in _FOLDER_IDS:
        try:
            import ctypes
            import uuid
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD), ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD), ("Data4", ctypes.c_ubyte * 8),
                ]

            u = uuid.UUID(_FOLDER_IDS[name])
            guid = GUID(u.time_low, u.time_mid, u.time_hi_version,
                        (ctypes.c_ubyte * 8)(*u.bytes[8:]))
            ptr = ctypes.c_wchar_p()
            fn = ctypes.windll.shell32.SHGetKnownFolderPath
            fn.argtypes = [ctypes.POINTER(GUID), wintypes.DWORD, wintypes.HANDLE,
                           ctypes.POINTER(ctypes.c_wchar_p)]
            fn.restype = ctypes.HRESULT
            fn(ctypes.byref(guid), 0, None, ctypes.byref(ptr))
            value = ptr.value
            ctypes.windll.ole32.CoTaskMemFree(ptr)
            if value:
                candidates.append(Path(value))
        except Exception:
            pass
    candidates += [home / name.capitalize(), home / "OneDrive" / name.capitalize()]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


def _folder_path(name: str) -> Path:
    return _screens_dir() if name == "screenshots" else _known_folder(name)


def _roots() -> list:
    return [_folder_path(n) for n in _FOLDERS]


def _inside(path, root) -> bool:
    try:
        p = os.path.normcase(os.path.realpath(str(path)))
        r = os.path.normcase(os.path.realpath(str(root)))
        return os.path.commonpath([p, r]) == r
    except ValueError:
        return False


def _startfile(path) -> None:
    os.startfile(str(path))  # Windows only; same as double-clicking


_STOP_WORDS = frozenset(
    {"the", "a", "an", "my", "of", "and", "file", "files", "document", "documents", "please"}
)


def _words(text: str) -> list:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()


def _search(query: str) -> list:
    words = [w for w in _words(query) if w not in _STOP_WORDS]
    if not words:
        return []
    found = []
    seen = set()
    scanned = 0

    def walk(folder, depth):
        nonlocal scanned
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return
        for e in entries:
            if scanned >= _MAX_SCAN:
                return
            name = e.name
            if name.startswith((".", "$")):
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    if depth < _MAX_DEPTH and name.lower() not in _SKIP_DIRS:
                        walk(e.path, depth + 1)
                    continue
                if not e.is_file(follow_symlinks=False):
                    continue
            except OSError:
                continue
            scanned += 1
            stem, ext = os.path.splitext(name)
            if ext.lower() not in _ALLOWED_EXT:
                continue
            stem_words = _words(stem)
            joined = " ".join(stem_words)
            if not all(w in joined for w in words):
                continue
            key = os.path.normcase(os.path.realpath(e.path))
            if key in seen:
                continue
            seen.add(key)
            try:
                mtime = e.stat().st_mtime
            except OSError:
                mtime = 0
            found.append((0 if [w for w in stem_words if w not in _STOP_WORDS] == words else 1, len(stem), -mtime, name, e.path))

    for root in _roots():
        walk(str(root), 0)
    found.sort()
    return [{"name": n, "path": p} for _a, _b, _c, n, p in found[:_MAX_MATCHES]]


def _check_file(path):
    """(Path, "") if the file may be opened, else (None, reason)."""
    p = Path(str(path))
    real = Path(os.path.realpath(str(p)))
    if p.suffix.lower() not in _ALLOWED_EXT or real.suffix.lower() not in _ALLOWED_EXT:
        return None, "BLOCKED_TYPE"
    if not real.is_file():
        return None, "NOT_FOUND"
    if not any(_inside(real, r) for r in _roots()):
        return None, "OUTSIDE"
    return real, ""


def _png_bytes(width: int, height: int, bgra: bytes) -> bytes:
    stride = width * 4
    raw = bytearray()
    out = bytearray(1 + width * 3)  # first byte is the PNG filter type: 0
    for y in range(height):
        row = bgra[y * stride:(y + 1) * stride]
        out[1::3] = row[2::4]
        out[2::3] = row[1::4]
        out[3::3] = row[0::4]
        raw += out

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 3)) + chunk(b"IEND", b""))


def _capture():
    """The whole virtual screen as (width, height, BGRA bytes). Windows only."""
    import ctypes
    from ctypes import wintypes

    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    try:
        user32.SetProcessDPIAware()  # real pixels, not scaled ones
    except Exception:
        pass
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, wintypes.HDC, ctypes.c_int, ctypes.c_int,
                             wintypes.DWORD]
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteDC.argtypes = [wintypes.HDC]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    left, top = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
    width, height = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
    if width <= 0 or height <= 0:
        raise RuntimeError("no screen")
    hdc = user32.GetDC(None)
    mem = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, width, height)
    old = gdi32.SelectObject(mem, bmp)
    try:
        if not gdi32.BitBlt(mem, 0, 0, width, height, hdc, left, top, 0x00CC0020 | 0x40000000):
            raise RuntimeError("capture failed")
        info = BITMAPINFOHEADER()
        info.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        info.biWidth, info.biHeight = width, -height  # top-down rows
        info.biPlanes, info.biBitCount, info.biCompression = 1, 32, 0
        buf = ctypes.create_string_buffer(width * height * 4)
        gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT,
                                    wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
                                    wintypes.UINT]
        if not gdi32.GetDIBits(mem, bmp, 0, height, buf, ctypes.byref(info), 0):
            raise RuntimeError("capture failed")
        return width, height, buf.raw
    finally:
        gdi32.SelectObject(mem, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem)
        user32.ReleaseDC(None, hdc)


def _prune(folder: Path) -> None:
    shots = sorted(p for p in folder.glob("screenshot-*.png") if p.is_file())
    for old in shots[:-_KEEP_SHOTS]:
        try:
            old.unlink()
        except OSError:
            pass


def _fail(message: str) -> ToolResult:
    return ToolResult(tool_name="desktop_actions", content=message, success=False)


def _ok(data: dict) -> ToolResult:
    return ToolResult(tool_name="desktop_actions", content=json.dumps(data), success=True)


@ToolRegistry.register("desktop_actions")
class DesktopActionsTool(BaseTool):
    """Open allowed folders and documents; take a screenshot."""

    tool_id = "desktop_actions"
    is_local = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="desktop_actions",
            description=(
                "Find a document by name, open Downloads, Documents, Desktop or "
                "Pictures, open a document from those folders, or take a "
                "screenshot. Only the voice command router may do these."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(_ACTIONS)},
                    "folder": {"type": "string", "enum": list(_FOLDERS)},
                    "query": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["action"],
            },
            category="system",
            required_capabilities=[],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = str(params.get("action") or "").strip().lower()
        if action not in _ACTIONS:
            return _fail("BAD_REQUEST: action")
        if params.get("_router_key") != ROUTER_KEY:
            return _fail("DENIED: only the voice router may do this")
        try:
            if action == "find_file":
                matches = _search(str(params.get("query") or ""))
                return _ok({"matches": matches, "count": len(matches)})
            if action == "open_folder":
                folder = str(params.get("folder") or "").strip().lower()
                if folder not in _FOLDERS:
                    return _fail("BAD_REQUEST: folder")
                path = _folder_path(folder)
                if folder == "screenshots":
                    path.mkdir(parents=True, exist_ok=True)
                if not Path(path).is_dir():
                    return _fail("NOT_FOUND")
                _startfile(path)
                return _ok({"opened": folder})
            if action == "open_file":
                target, why = _check_file(params.get("path") or "")
                if target is None:
                    return _fail(why)
                _startfile(target)
                return _ok({"name": target.name})
            # screenshot
            folder = _screens_dir()
            folder.mkdir(parents=True, exist_ok=True)
            width, height, data = _capture()
            png = _png_bytes(width, height, data)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = folder / ("screenshot-%s.png" % stamp)
            n = 1
            while path.exists():
                n += 1
                path = folder / ("screenshot-%s-%d.png" % (stamp, n))
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_bytes(png)
            os.replace(tmp, path)
            _prune(folder)
            return _ok({"name": path.name, "width": width, "height": height})
        except Exception as exc:
            return _fail("UNAVAILABLE: %s" % type(exc).__name__)
