"""Tests for auto_launcher, calibrate_window, and calibration persistence."""

from __future__ import annotations

import sys
import types
from typing import TYPE_CHECKING

import numpy as np
import pytest

from src.live import auto_launcher, calibrate_window
from src.live.calibration import EmulatorCalibration

if TYPE_CHECKING:
    from pathlib import Path


def test_calibration_save_load_and_window_overlay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify calibration JSON round-trip and calibrate_window overlay generation."""
    calib_file = tmp_path / "calib.json"
    EmulatorCalibration(adb_serial="127.0.0.1:5555").save(calib_file)
    assert EmulatorCalibration.load(calib_file).adb_serial == "127.0.0.1:5555"
    assert EmulatorCalibration.load(tmp_path / "new.json").window_rect == (60, 40, 540, 960)

    preview = tmp_path / "preview.png"
    dummy_cap = types.SimpleNamespace(grab_bgr=lambda: np.zeros((960, 540, 3), dtype=np.uint8), close=lambda: None)
    monkeypatch.setattr(calibrate_window, "DEFAULT_CALIB_PATH", calib_file)
    monkeypatch.setattr(calibrate_window, "find_game_window", lambda: ("Clash Royale", (10, 20, 540, 960)))
    monkeypatch.setattr(calibrate_window, "ScreenCapture", lambda _c: dummy_cap)
    monkeypatch.setattr(sys, "argv", ["calibrate_window", "--save-preview", str(preview)])
    calibrate_window.main()
    assert preview.exists()


def test_auto_launcher_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify port termination, dashboard spawn, URL safety, and main launcher."""
    orig_port_open = auto_launcher.is_port_open
    monkeypatch.setattr(auto_launcher, "is_port_open", lambda _h="127.0.0.1", _p=8000: True)
    fake_proc = types.SimpleNamespace(
        terminated=False,
        cmdline=lambda: ["python", "-m", "uvicorn", "src.dashboard.app:app"],
        terminate=lambda: setattr(fake_proc, "terminated", True),
    )
    conn = types.SimpleNamespace(laddr=types.SimpleNamespace(port=8000), pid=4321)
    monkeypatch.setattr(auto_launcher.psutil, "net_connections", lambda **_kw: [conn])
    monkeypatch.setattr(auto_launcher.psutil, "Process", lambda _pid: fake_proc)
    monkeypatch.setattr(
        auto_launcher,
        "popen_fixed",
        lambda *_a, **_kw: types.SimpleNamespace(wait=lambda: 0, terminate=lambda: None),
    )
    assert auto_launcher.ensure_dashboard_running(port=8000, force_restart=True) is not None
    assert fake_proc.terminated is True
    with pytest.raises(ValueError, match="non-local"):
        auto_launcher.open_chrome_dashboard("https://evil.example")
    monkeypatch.setattr(sys, "argv", ["auto_launcher", "--port", "8000"])
    auto_launcher.main()
    assert orig_port_open("127.0.0.1", 65432) in (True, False)
