"""Plug-and-play DPI-aware screen capture with automatic 9:16 playfield cropping."""

from __future__ import annotations

import importlib
import logging
import shutil
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np
from PIL import ImageGrab

from src.live.calibration import (
    SAFE_SERIAL_RE,
    EmulatorCalibration,
    WindowInfo,
    detect_playfield_rect,
    find_clash_window,
)
from src.live.safe_proc import SubprocessError, run_fixed
from src.live.win32 import enable_dpi_awareness

if TYPE_CHECKING:
    from types import ModuleType

logger = logging.getLogger(__name__)


class _MSSHandle(Protocol):
    """Minimal protocol for an active mss screen capture session."""

    def grab(self, monitor: dict[str, int]) -> object:
        """Capture a raw BGRA monitor region."""
        ...

    def close(self) -> None:
        """Release capture resources."""
        ...


def _load_mss() -> ModuleType | None:
    """Lazily import mss if installed, returning None otherwise."""
    try:
        return importlib.import_module("mss")
    except ImportError:
        return None


mss = _load_mss()


class ScreenCapture:
    """Captures Clash Royale playfield automatically from Google Play Games, BlueStacks, or LDPlayer."""

    def __init__(
        self,
        calib: EmulatorCalibration,
        use_adb_screencap: bool = False,
        auto_detect_window: bool = True,
    ) -> None:
        """Initialize screen or ADB frame capture with serial validation."""
        if not SAFE_SERIAL_RE.match(calib.adb_serial):
            raise ValueError(f"Invalid ADB serial format: {calib.adb_serial}")
        enable_dpi_awareness()
        self.calib = calib
        self.use_adb_screencap = use_adb_screencap
        self.auto_detect_window = auto_detect_window
        self._sct: _MSSHandle | None = mss.mss() if (not use_adb_screencap and mss is not None) else None
        self.last_window_info: WindowInfo | None = None
        self.last_playfield_rect: tuple[int, int, int, int] | None = None

    def _grab_adb_bgr(self) -> np.ndarray:
        """Capture frame via ADB exec-out screencap."""
        adb_exe = shutil.which("adb")
        if adb_exe is None:
            raise FileNotFoundError("adb executable not found on PATH")
        try:
            proc = run_fixed([adb_exe, "-s", self.calib.adb_serial, "exec-out", "screencap", "-p"], timeout=3.0)
            if proc.returncode == 0 and isinstance(proc.stdout, bytes) and proc.stdout:
                img = cv2.imdecode(np.frombuffer(proc.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    return img
        except (SubprocessError, OSError, ValueError) as exc:
            logger.warning("ADB screencap failed: %s", exc)
        return np.zeros((self.calib.adb_height, self.calib.adb_width, 3), dtype=np.uint8)

    def _grab_window_bgr(self) -> np.ndarray:
        """Capture window region via mss or PIL ImageGrab fallback."""
        if self.auto_detect_window:
            found = find_clash_window()
            if found is not None:
                self.last_window_info = found
                self.calib.window_rect = (found["left"], found["top"], found["width"], found["height"])
        left, top, width, height = self.calib.window_rect
        if self._sct is not None:
            raw = np.asarray(self._sct.grab({"left": left, "top": top, "width": width, "height": height}))
            return np.asarray(cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR))
        img_rgb = np.asarray(ImageGrab.grab(bbox=(left, top, left + width, top + height)))
        return np.asarray(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
        """Capture a BGR frame from the Clash Royale window or ADB screencap."""
        if self.use_adb_screencap:
            return self._grab_adb_bgr()
        frame = self._grab_window_bgr()
        if crop_playfield and frame.size > 0:
            x0, y0, pw, ph = detect_playfield_rect(frame)
            wx, wy = self.calib.window_rect[0], self.calib.window_rect[1]
            self.last_playfield_rect = (wx + x0, wy + y0, pw, ph)
            return frame[y0 : y0 + ph, x0 : x0 + pw]
        return frame

    def close(self) -> None:
        """Release underlying MSS screen capture handles."""
        if self._sct is not None:
            self._sct.close()
            self._sct = None
