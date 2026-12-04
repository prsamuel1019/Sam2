"""DPI-aware window auto-detection, 9:16 playfield cropping, and calibration helpers."""

from __future__ import annotations

import ctypes
import json
import re
import sys
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CALIB_PATH = ROOT_DIR / "data" / "calibration.json"
SAFE_SERIAL_RE = re.compile(r"^[A-Za-z0-9.:_-]{1,64}$")

# Ensure Windows returns physical pixels so screen capture and mouse clicks align 1:1
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


@dataclass
class EmulatorCalibration:
    # Client rect of the game window (left, top, width, height in physical pixels)
    window_rect: tuple[int, int, int, int] = (60, 40, 540, 960)
    adb_serial: str = "127.0.0.1:5555"
    adb_width: int = 1080
    adb_height: int = 1920

    # Normalized [x1, y1, x2, y2] regions inside the 9:16 Clash Royale playfield
    arena_norm: tuple[float, float, float, float] = (0.055, 0.095, 0.945, 0.775)
    elixir_bar_norm: tuple[float, float, float, float] = (0.270, 0.955, 0.940, 0.988)
    hand_slots_norm: tuple[tuple[float, float, float, float], ...] = (
        (0.23, 0.815, 0.39, 0.935),
        (0.42, 0.815, 0.58, 0.935),
        (0.60, 0.815, 0.76, 0.935),
        (0.79, 0.815, 0.95, 0.935),
    )

    def save(self, path: Path = DEFAULT_CALIB_PATH) -> None:
        """Persist calibration settings to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CALIB_PATH) -> EmulatorCalibration:
        """Load calibration settings from JSON or write defaults if absent."""
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            window_rect=tuple(data["window_rect"]),
            adb_serial=data["adb_serial"],
            adb_width=int(data["adb_width"]),
            adb_height=int(data["adb_height"]),
            arena_norm=tuple(data["arena_norm"]),
            elixir_bar_norm=tuple(data["elixir_bar_norm"]),
            hand_slots_norm=tuple(tuple(s) for s in data["hand_slots_norm"]),
        )


def compute_playfield_rect(win_w: int, win_h: int) -> tuple[int, int, int, int]:
    """
    Return (x0, y0, pw, ph) of the 9:16 Clash Royale playfield inside any window.
    Handles both Portrait windows and centered Widescreen Google Play Games windows.
    """
    if win_w <= int(win_h * 0.72):
        return 0, 0, win_w, win_h
    pw = int(round(win_h * (9.0 / 16.0)))
    x0 = max(0, (win_w - pw) // 2)
    return x0, 0, pw, win_h


def find_clash_window() -> dict[str, Any] | None:
    """Auto-locate the visible Clash Royale / Google Play Games / BlueStacks / LDPlayer client rect."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    candidates: list[tuple[int, dict[str, Any]]] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: Any, _lparam: Any) -> bool:
        """Inspect each top-level visible window and record matching game rects."""
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        low = title.lower()
        priority = -1
        if "clash royale" in low:
            priority = 0
        elif "google play games" in low:
            priority = 1
        elif any(tag in low for tag in ("ldplayer", "dnplayer", "bluestacks", "mumu")):
            priority = 2

        if priority >= 0:
            rect = wintypes.RECT()
            if user32.GetClientRect(hwnd, ctypes.byref(rect)):
                pt = wintypes.POINT(0, 0)
                user32.ClientToScreen(hwnd, ctypes.byref(pt))
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w >= 280 and h >= 420:
                    candidates.append(
                        (
                            priority,
                            {
                                "left": int(pt.x),
                                "top": int(pt.y),
                                "width": int(w),
                                "height": int(h),
                                "title": title,
                                "hwnd": int(hwnd),
                                "is_adb": priority == 2,
                            },
                        )
                    )
        return True

    user32.EnumWindows(EnumWindowsProc(_callback), 0)
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def norm_box_to_pixels(
    box_norm: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Convert normalized [x1, y1, x2, y2] coordinates to integer pixel bounds."""
    x1, y1, x2, y2 = box_norm
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def tile_to_playfield_norm(tile_x: int, tile_y: int, calib: EmulatorCalibration) -> tuple[float, float]:
    """Map an 18x32 arena tile index to normalized playfield coordinates."""
    ax1, ay1, ax2, ay2 = calib.arena_norm
    nx = ax1 + ((max(0, min(17, tile_x)) + 0.5) / 18.0) * (ax2 - ax1)
    ny = ay1 + ((max(0, min(31, tile_y)) + 0.5) / 32.0) * (ay2 - ay1)
    return nx, ny


def slot_to_playfield_norm(slot: int, calib: EmulatorCalibration) -> tuple[float, float]:
    """Return normalized center coordinates of hand slot 0..3."""
    sx1, sy1, sx2, sy2 = calib.hand_slots_norm[max(0, min(3, slot))]
    return 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)


def tile_to_adb_coords(tile_x: int, tile_y: int, calib: EmulatorCalibration) -> tuple[int, int]:
    """Map an 18x32 arena tile index to ADB screen pixel coordinates."""
    nx, ny = tile_to_playfield_norm(tile_x, tile_y, calib)
    return int(round(nx * calib.adb_width)), int(round(ny * calib.adb_height))


def slot_to_adb_coords(slot: int, calib: EmulatorCalibration) -> tuple[int, int]:
    """Map hand slot 0..3 to ADB screen pixel coordinates."""
    nx, ny = slot_to_playfield_norm(slot, calib)
    return int(round(nx * calib.adb_width)), int(round(ny * calib.adb_height))
