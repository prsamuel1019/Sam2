"""Low-latency screen capture for BlueStacks/LDPlayer on Windows."""

from __future__ import annotations

import subprocess
from typing import Optional

import cv2
import numpy as np
from PIL import ImageGrab

try:
    import mss  # type: ignore
except ImportError:
    mss = None

from src.live.calibration import EmulatorCalibration


class ScreenCapture:
    """Captures emulator viewport via mss (if installed) or PIL ImageGrab, with ADB fallback."""

    def __init__(self, calib: EmulatorCalibration, use_adb_screencap: bool = False) -> None:
        self.calib = calib
        self.use_adb_screencap = use_adb_screencap
        self._sct = mss.mss() if (not use_adb_screencap and mss is not None) else None

    def grab_bgr(self) -> np.ndarray:
        if self.use_adb_screencap:
            proc = subprocess.run(
                ["adb", "-s", self.calib.adb_serial, "exec-out", "screencap", "-p"],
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

        left, top, width, height = self.calib.window_rect
        if self._sct is not None:
            monitor = {"left": left, "top": top, "width": width, "height": height}
            raw = np.asarray(self._sct.grab(monitor))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

        img_rgb = np.asarray(ImageGrab.grab(bbox=(left, top, left + width, top + height)))
        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None
