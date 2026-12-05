"""Plug-and-play input controller for Google Play Games PC (Win32) and BlueStacks/LDPlayer (ADB)."""

from __future__ import annotations

import logging
import shutil
import sys
import time

from src.live.calibration import (
    SAFE_SERIAL_RE,
    EmulatorCalibration,
    WindowInfo,
    compute_playfield_rect,
    find_clash_window,
    slot_to_adb_coords,
    slot_to_playfield_norm,
    tile_to_adb_coords,
    tile_to_playfield_norm,
)
from src.live.safe_proc import SubprocessError, run_fixed
from src.live.win32 import ensure_foreground, is_left_mouse_down, win32_click
from src.spec import ARENA_H, ARENA_W, HAND_SIZE

logger = logging.getLogger(__name__)
CLICK_GAP_SEC: float = 0.06


def _resolve_adb_path() -> str:
    """Resolve full path to adb executable on PATH or raise FileNotFoundError."""
    adb_exe = shutil.which("adb")
    if adb_exe is None:
        raise FileNotFoundError("adb executable not found on PATH")
    return adb_exe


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
        if not SAFE_SERIAL_RE.match(calib.adb_serial):
            raise ValueError(f"Invalid ADB serial format: {calib.adb_serial}")
        self.calib = calib
        self.dry_run = dry_run
        self.min_action_interval = min_action_interval
        self.input_mode = input_mode
        self._last_play_ts = 0.0
        self.detected_playfield: tuple[int, int, int, int] | None = None

    def sync_window_mode(self, win_info: WindowInfo | None) -> None:
        """Prefer ADB tap mode for detected emulators when adb is available, else Win32."""
        if (
            win_info is not None
            and win_info.get("is_adb")
            and shutil.which("adb") is not None
            and self.input_mode != "adb"
        ):
            self.input_mode = "adb"
            if not self.connect():
                self.input_mode = "win32"

    def connect(self) -> bool:
        """Connect to ADB device if using ADB mode; returns True immediately for Win32/dry-run."""
        if self.dry_run or self.input_mode == "win32":
            return True
        try:
            res = run_fixed([_resolve_adb_path(), "connect", self.calib.adb_serial], timeout=4.0, text=True)
            return res.returncode == 0
        except (SubprocessError, OSError, ValueError) as exc:
            logger.warning("ADB connect failed: %s", exc)
            return False

    def _playfield_origin(self, win_info: WindowInfo | None) -> tuple[int, int, int, int, int | None]:
        """Compute playfield origin rect (px0, py0, pw, ph, hwnd) from window info."""
        hwnd: int | None = win_info["hwnd"] if win_info is not None else None
        if self.detected_playfield is not None:
            px0, py0, pw, ph = self.detected_playfield
            return px0, py0, pw, ph, hwnd
        if win_info is not None:
            left, top, w, h = win_info["left"], win_info["top"], win_info["width"], win_info["height"]
        else:
            left, top, w, h = self.calib.window_rect
        x0, y0, pw, ph = compute_playfield_rect(w, h)
        return left + x0, top + y0, pw, ph, hwnd

    def _click_win32(self, card_slot: int, tile_x: int, tile_y: int) -> bool:
        """Execute calibrated two-step Win32 click bounded inside the detected window rect."""
        if sys.platform != "win32" or is_left_mouse_down():
            return False
        win_info = find_clash_window()
        px0, py0, pw, ph, hwnd = self._playfield_origin(win_info)
        if not ensure_foreground(hwnd):
            return False
        snx, sny = slot_to_playfield_norm(card_slot, self.calib)
        tnx, tny = tile_to_playfield_norm(tile_x, tile_y, self.calib)
        sx, sy = round(px0 + snx * pw), round(py0 + sny * ph)
        tx, ty = round(px0 + tnx * pw), round(py0 + tny * ph)
        bx, by, bw, bh = (
            (win_info["left"], win_info["top"], win_info["width"], win_info["height"])
            if win_info is not None
            else (px0, py0, pw, ph)
        )
        if not (bx <= sx < bx + bw and by <= sy < by + bh and bx <= tx < bx + bw and by <= ty < by + bh):
            logger.warning("Refused out-of-window click: slot=(%d,%d) tile=(%d,%d)", sx, sy, tx, ty)
            return False
        win32_click(sx, sy)
        time.sleep(CLICK_GAP_SEC)
        win32_click(tx, ty)
        return True

    def _tap_adb(self, card_slot: int, tile_x: int, tile_y: int) -> bool:
        """Execute calibrated two-step ADB input tap for card selection and tile drop."""
        sx, sy = slot_to_adb_coords(card_slot, self.calib)
        tx, ty = tile_to_adb_coords(tile_x, tile_y, self.calib)
        try:
            adb_exe = _resolve_adb_path()
            run_fixed([adb_exe, "-s", self.calib.adb_serial, "shell", "input", "tap", str(sx), str(sy)], timeout=2.0)
            time.sleep(CLICK_GAP_SEC)
            run_fixed([adb_exe, "-s", self.calib.adb_serial, "shell", "input", "tap", str(tx), str(ty)], timeout=2.0)
            return True
        except (SubprocessError, OSError, ValueError) as exc:
            logger.warning("ADB tap failed: %s", exc)
            return False

    def play_card(self, card_slot: int, tile_x: int, tile_y: int) -> bool:
        """Select card_slot (0..3) and drop at (tile_x, tile_y) respecting cooldown & safety."""
        if not (0 <= card_slot < HAND_SIZE) or not (0 <= tile_x < ARENA_W and 0 <= tile_y < ARENA_H):
            return False
        now = time.perf_counter()
        if now - self._last_play_ts < self.min_action_interval:
            return False
        if self.dry_run:
            self._last_play_ts = now
            return True
        ok = (
            self._click_win32(card_slot, tile_x, tile_y)
            if self.input_mode == "win32"
            else self._tap_adb(card_slot, tile_x, tile_y)
        )
        if ok:
            self._last_play_ts = now
        return ok
