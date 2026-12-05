"""Tests for ScreenCapture ADB and window-capture branches."""

from __future__ import annotations

import types

import cv2
import numpy as np
import pytest

from src.live import screen_capture
from src.live.calibration import EmulatorCalibration, compute_playfield_rect


def test_compute_playfield_widescreen_crop() -> None:
    """Verify 1920x1080 widescreen auto-crops to centered 9:16 playfield."""
    x0, y0, pw, ph = compute_playfield_rect(1920, 1080)
    assert y0 == 0
    assert ph == 1080
    assert 605 <= pw <= 610
    assert x0 > 600


def test_adb_screencap_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ADB screencap decode, fallback zero-frame, and missing adb error."""
    with pytest.raises(ValueError, match="Invalid ADB serial"):
        screen_capture.ScreenCapture(EmulatorCalibration(adb_serial="bad;serial"))
    cap = screen_capture.ScreenCapture(EmulatorCalibration(), use_adb_screencap=True, auto_detect_window=False)
    ok, png_buf = cv2.imencode(".png", np.full((64, 36, 3), 90, dtype=np.uint8))
    assert ok
    monkeypatch.setattr(screen_capture.shutil, "which", lambda _n: "/usr/bin/adb")
    monkeypatch.setattr(
        screen_capture,
        "run_fixed",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout=png_buf.tobytes()),
    )
    assert cap.grab_bgr().shape == (64, 36, 3)
    monkeypatch.setattr(
        screen_capture,
        "run_fixed",
        lambda *_a, **_kw: types.SimpleNamespace(returncode=1, stdout=b""),
    )
    assert cap.grab_bgr().shape == (1920, 1080, 3)


def test_window_capture_mss_and_imagegrab(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify mss window capture cropping, close(), and ImageGrab fallback."""

    class DummyMSS:
        def grab(self, mon: dict[str, int]) -> np.ndarray:
            return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

        def close(self) -> None:
            pass

    monkeypatch.setattr(screen_capture, "mss", types.SimpleNamespace(mss=DummyMSS))
    monkeypatch.setattr(
        screen_capture, "find_clash_window", lambda: {"left": 0, "top": 0, "width": 1920, "height": 1080, "title": "CR"}
    )
    cap = screen_capture.ScreenCapture(EmulatorCalibration(), use_adb_screencap=False, auto_detect_window=True)
    assert cap.grab_bgr(crop_playfield=True).shape[0] == 1080
    cap.close()

    monkeypatch.setattr(screen_capture, "mss", None)
    monkeypatch.setattr(
        screen_capture.ImageGrab,
        "grab",
        lambda bbox: np.zeros((bbox[3] - bbox[1], bbox[2] - bbox[0], 3), dtype=np.uint8),
    )
    ig = screen_capture.ScreenCapture(EmulatorCalibration(), use_adb_screencap=False, auto_detect_window=False)
    assert ig.grab_bgr(crop_playfield=False).shape == (960, 540, 3)
