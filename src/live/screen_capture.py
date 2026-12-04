"""Plug-and-play DPI-aware screen capture with automatic 9:16 playfield cropping."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import cv2
import numpy as np
from PIL import ImageGrab

from src.live.calibration import SAFE_SERIAL_RE, EmulatorCalibration, compute_playfield_rect, find_clash_window

mss: Any
try:
    import mss as _mss  # type: ignore

    mss = _mss
except ImportError:
    mss = None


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
        self.calib = calib
        self.use_adb_screencap = use_adb_screencap
        self.auto_detect_window = auto_detect_window
        self._sct = mss.mss() if (not use_adb_screencap and mss is not None) else None
        self.last_window_info: dict[str, Any] | None = None

    def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
        """Capture a BGR frame from the Clash Royale window or ADB screencap."""
        if self.use_adb_screencap:
            adb_exe = shutil.which("adb")
            if adb_exe is None:
                raise FileNotFoundError("adb executable not found on PATH")
            proc = subprocess.run(  # nosec B603 - fixed arg list; resolved adb path and validated serial
                [adb_exe, "-s", self.calib.adb_serial, "exec-out", "screencap", "-p"],
                capture_output=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                arr = np.frombuffer(proc.stdout, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    return img
            return np.zeros((self.calib.adb_height, self.calib.adb_width, 3), dtype=np.uint8)

        if self.auto_detect_window:
            found = find_clash_window()
            if found is not None:
                self.last_window_info = found
                self.calib.window_rect = (found["left"], found["top"], found["width"], found["height"])

        left, top, width, height = self.calib.window_rect
        if self._sct is not None:
            monitor = {"left": left, "top": top, "width": width, "height": height}
            raw = np.asarray(self._sct.grab(monitor))
            frame = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        else:
            img_rgb = np.asarray(ImageGrab.grab(bbox=(left, top, left + width, top + height)))
            frame = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        if crop_playfield and frame.size > 0:
            fh, fw = frame.shape[:2]
            x0, y0, pw, ph = compute_playfield_rect(fw, fh)
            return frame[y0 : y0 + ph, x0 : x0 + pw]
        return frame

    def close(self) -> None:
        """Release underlying MSS screen capture handles."""
        if self._sct is not None:
            self._sct.close()
            self._sct = None
