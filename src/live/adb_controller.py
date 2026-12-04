"""Plug-and-play input controller for Google Play Games PC (Win32) and BlueStacks/LDPlayer (ADB)."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import time
from typing import Any

from src.live.calibration import (
    SAFE_SERIAL_RE,
    EmulatorCalibration,
    compute_playfield_rect,
    find_clash_window,
    slot_to_adb_coords,
    slot_to_playfield_norm,
    tile_to_adb_coords,
    tile_to_playfield_norm,
)

_SAFE_SERIAL_RE = SAFE_SERIAL_RE


def _resolve_adb_path() -> str:
    """Resolve full path to adb executable on PATH or raise FileNotFoundError."""
    adb_exe = shutil.which("adb")
    if adb_exe is None:
        raise FileNotFoundError("adb executable not found on PATH")
    return adb_exe


def _ensure_foreground(hwnd: int | None) -> bool:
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
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)
    time.sleep(0.03)
    return True


def _win32_click(screen_x: int, screen_y: int) -> None:
    """Send a bounded physical mouse click at screen coordinates."""
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    user32.SetCursorPos(int(screen_x), int(screen_y))
    time.sleep(0.02)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    time.sleep(0.025)
    user32.mouse_event(0x0004, 0, 0, 0, 0)


class ADBController:
    """Sends calibrated card-select + tile-drop inputs via Win32 clicks or validated ADB."""

    def __init__(
        self,
        calib: EmulatorCalibration,
        dry_run: bool = True,
        min_action_interval: float = 1.4,
        input_mode: str = "win32",
    ) -> None:
        """Validate ADB serial and configure dry-run/cooldown controller state."""
        if not _SAFE_SERIAL_RE.match(calib.adb_serial):
            raise ValueError(f"Invalid ADB serial format: {calib.adb_serial}")
        self.calib = calib
        self.dry_run = dry_run
        self.min_action_interval = min_action_interval
        self.input_mode = input_mode
        self._last_play_ts = 0.0

    def connect(self) -> bool:
        """Connect to ADB device if using ADB mode; returns True immediately for Win32/dry-run."""
        if self.dry_run or self.input_mode == "win32":
            return True
        res = subprocess.run(  # nosec B603 - fixed arg list; resolved adb path and regex-validated serial
            [_resolve_adb_path(), "connect", self.calib.adb_serial],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        return res.returncode == 0

    def _playfield_origin(self, win_info: dict[str, Any] | None) -> tuple[int, int, int, int, int | None]:
        """Compute playfield origin rect (px0, py0, pw, ph, hwnd) from window info."""
        if win_info is not None:
            left, top, w, h = win_info["left"], win_info["top"], win_info["width"], win_info["height"]
            hwnd = win_info.get("hwnd")
        else:
            left, top, w, h = self.calib.window_rect
            hwnd = None
        x0, y0, pw, ph = compute_playfield_rect(w, h)
        return left + x0, top + y0, pw, ph, hwnd

    def play_card(self, card_slot: int, tile_x: int, tile_y: int) -> bool:
        """Select card_slot (0..3) and drop at (tile_x, tile_y) respecting cooldown & safety."""
        if card_slot not in (0, 1, 2, 3):
            return False
        if not (0 <= tile_x <= 17 and 0 <= tile_y <= 31):
            return False

        now = time.perf_counter()
        if now - self._last_play_ts < self.min_action_interval:
            return False

        self._last_play_ts = now
        if self.dry_run:
            return True

        if self.input_mode == "win32":
            if sys.platform != "win32":
                return False
            if ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000:
                return False
            win_info = find_clash_window()
            px0, py0, pw, ph, hwnd = self._playfield_origin(win_info)
            if not _ensure_foreground(hwnd):
                return False
            snx, sny = slot_to_playfield_norm(card_slot, self.calib)
            tnx, tny = tile_to_playfield_norm(tile_x, tile_y, self.calib)
            _win32_click(int(round(px0 + snx * pw)), int(round(py0 + sny * ph)))
            time.sleep(0.06)
            _win32_click(int(round(px0 + tnx * pw)), int(round(py0 + tny * ph)))
            return True

        sx, sy = slot_to_adb_coords(card_slot, self.calib)
        tx, ty = tile_to_adb_coords(tile_x, tile_y, self.calib)
        adb_exe = _resolve_adb_path()
        subprocess.run(  # nosec B603 - fixed arg list; validated serial and integer screen coordinates
            [adb_exe, "-s", self.calib.adb_serial, "shell", "input", "tap", str(sx), str(sy)],
            capture_output=True,
            timeout=2,
            check=False,
        )
        time.sleep(0.06)
        subprocess.run(  # nosec B603 - fixed arg list; validated serial and integer screen coordinates
            [adb_exe, "-s", self.calib.adb_serial, "shell", "input", "tap", str(tx), str(ty)],
            capture_output=True,
            timeout=2,
            check=False,
        )
        return True
