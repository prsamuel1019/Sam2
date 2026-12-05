"""Isolated Windows-only Win32 window detection, DPI, and mouse input helpers."""

from __future__ import annotations

import ctypes
import logging
import sys
import time
from ctypes import wintypes
from typing import Protocol, TypedDict

logger = logging.getLogger(__name__)

MOUSEEVENTF_LEFTDOWN: int = 0x0002
MOUSEEVENTF_LEFTUP: int = 0x0004
INPUT_MOUSE: int = 0
ASFW_ANY: int = -1
VK_LBUTTON: int = 0x01
MIN_WIN_W: int = 280
MIN_WIN_H: int = 420
GAME_WIN_W: int = 250
GAME_WIN_H: int = 350
ADB_PRIORITY: int = 2


class WindowInfo(TypedDict):
    """Detected game/emulator client window metadata."""

    left: int
    top: int
    width: int
    height: int
    title: str
    hwnd: int
    is_adb: bool


def enable_dpi_awareness() -> None:
    """Request per-monitor DPI awareness on Windows so pixels align 1:1."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            return


def _window_priority(title: str) -> int:
    """Return match priority (0=Clash Royale, 1=GPG, 2=emulator, -1=none)."""
    low = title.lower()
    if "clash royale" in low:
        return 0
    if "google play games" in low:
        return 1
    if any(tag in low for tag in ("ldplayer", "dnplayer", "bluestacks", "mumu")):
        return 2
    return -1


class _TitleReader(Protocol):
    """Minimal user32 protocol for reading Win32 window titles."""

    def GetWindowTextLengthW(self, hwnd: int) -> int: ...  # noqa: N802 — Win32 API mandates PascalCase method names
    def GetWindowTextW(  # noqa: N802 — Win32 API mandates PascalCase method names
        self, hwnd: int, buf: ctypes.Array[ctypes.c_wchar], max_count: int
    ) -> int: ...


def _read_window_title(user32: _TitleReader, hwnd: int) -> str:
    """Read UTF-16 title of a Win32 window handle."""
    length = int(user32.GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return str(buf.value)


def find_clash_window() -> WindowInfo | None:
    """Auto-locate the visible Clash Royale / Google Play Games / BlueStacks / LDPlayer client rect."""
    if sys.platform != "win32":
        return None
    enable_dpi_awareness()
    user32 = ctypes.windll.user32
    candidates: list[tuple[int, WindowInfo]] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        """Inspect each top-level visible window and record matching game rects."""
        if not user32.IsWindowVisible(hwnd):
            return True
        title = _read_window_title(user32, hwnd)
        priority = _window_priority(title)
        rect = wintypes.RECT()
        if priority >= 0 and user32.GetClientRect(hwnd, ctypes.byref(rect)):
            pt = wintypes.POINT(0, 0)
            user32.ClientToScreen(hwnd, ctypes.byref(pt))
            w, h = rect.right - rect.left, rect.bottom - rect.top
            if w >= MIN_WIN_W and h >= MIN_WIN_H:
                info: WindowInfo = {
                    "left": int(pt.x),
                    "top": int(pt.y),
                    "width": int(w),
                    "height": int(h),
                    "title": title,
                    "hwnd": int(hwnd),
                    "is_adb": priority == ADB_PRIORITY,
                }
                candidates.append((priority, info))
        return True

    user32.EnumWindows(enum_proc(_callback), 0)
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def find_game_window(
    keywords: tuple[str, ...] = ("Clash Royale", "Google Play Games", "BlueStacks", "LDPlayer"),
) -> tuple[str, tuple[int, int, int, int]] | None:
    """Locate the first visible matching game/emulator window and its screen rect."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    matches: list[tuple[str, tuple[int, int, int, int]]] = []

    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        """Collect title and bounds of matching visible game windows."""
        if not user32.IsWindowVisible(hwnd):
            return True
        title = _read_window_title(user32, hwnd)
        if any(kw.lower() in title.lower() for kw in keywords):
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            w, h = rect.right - rect.left, rect.bottom - rect.top
            if w >= GAME_WIN_W and h >= GAME_WIN_H:
                matches.append((title, (int(rect.left), int(rect.top), int(w), int(h))))
        return True

    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(_enum_cb)
    user32.EnumWindows(enum_proc, 0)
    return matches[0] if matches else None


def is_left_mouse_down() -> bool:
    """Return True if the physical left mouse button is currently pressed on Windows."""
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)


def ensure_foreground(hwnd: int | None) -> bool:
    """Bring target game window to foreground without stealing focus if minimized."""
    if not hwnd or sys.platform != "win32":
        return True
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    if user32.IsIconic(hwnd):
        return False
    fg = user32.GetForegroundWindow()
    if fg == hwnd:
        return True
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.AllowSetForegroundWindow(ASFW_ANY)
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    time.sleep(0.03)
    return True


class _MouseInput(ctypes.Structure):
    """Win32 MOUSEINPUT structure for SendInput."""

    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _Input(ctypes.Structure):
    """Win32 INPUT union wrapper for mouse events."""

    _fields_ = [("type", wintypes.DWORD), ("mi", _MouseInput)]


def win32_click(screen_x: int, screen_y: int) -> None:
    """Send a bounded physical mouse click at screen coordinates via SendInput."""
    if sys.platform != "win32":
        return
    enable_dpi_awareness()
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(screen_x), int(screen_y))
    time.sleep(0.03)
    down = _Input(type=INPUT_MOUSE, mi=_MouseInput(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0))
    up = _Input(type=INPUT_MOUSE, mi=_MouseInput(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0))
    sent_down = user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(_Input))
    time.sleep(0.04)
    sent_up = user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_Input))
    if not sent_down or not sent_up:
        logger.warning("Win32 SendInput blocked (likely UIPI); run terminal as Administrator if game is elevated")
