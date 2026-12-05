"""Tests for ADBController input dispatch, cooldowns, and platform guards."""

from __future__ import annotations

import sys
import types

import pytest

from src.live import adb_controller as adb_mod
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration


def test_adb_controller_dry_run_and_invalid_serial() -> None:
    """Verify dry-run play_card bounds and invalid ADB serial rejection."""
    ctrl = ADBController(EmulatorCalibration(), dry_run=True, min_action_interval=0.0)
    assert ctrl.connect()
    assert ctrl.play_card(0, 9, 20)
    assert not ctrl.play_card(4, 0, 0)
    with pytest.raises(ValueError, match="Invalid ADB serial format"):
        ADBController(EmulatorCalibration(adb_serial="127.0.0.1:5555;rm -rf /"), dry_run=True)


def test_adb_mode_tap_cooldown_and_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ADB tap sequence, action cooldown, failure exit, and missing adb error."""
    orig_resolver = adb_mod._resolve_adb_path
    ctrl = ADBController(EmulatorCalibration(), dry_run=False, min_action_interval=10.0, input_mode="adb")
    calls: list[list[str]] = []
    monkeypatch.setattr(adb_mod, "_resolve_adb_path", lambda: "/usr/bin/adb")
    monkeypatch.setattr(
        adb_mod, "run_fixed", lambda cmd, **_kw: (calls.append(cmd), types.SimpleNamespace(returncode=0))[1]
    )
    assert ctrl.connect() is True
    assert ctrl.play_card(0, 8, 22) is True
    assert ctrl.play_card(1, 8, 22) is False
    assert len(calls) == 3

    monkeypatch.setattr(adb_mod, "run_fixed", lambda *_a, **_kw: types.SimpleNamespace(returncode=1))
    assert ctrl.connect() is False
    monkeypatch.setattr(adb_mod.shutil, "which", lambda _n: None)
    with pytest.raises(FileNotFoundError):
        orig_resolver()


def test_win32_platform_guards_and_clicks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Win32 clicks safely no-op on Linux and click playfield coords on Windows."""
    orig_platform = sys.platform
    monkeypatch.setattr(sys, "platform", "linux")
    ctrl = ADBController(EmulatorCalibration(), dry_run=False, min_action_interval=0.0, input_mode="win32")
    assert ctrl.play_card(0, 8, 22) is False
    if orig_platform == "win32":
        monkeypatch.setattr(sys, "platform", "win32")
        clicks: list[tuple[int, int]] = []
        monkeypatch.setattr(adb_mod, "is_left_mouse_down", lambda: False)
        monkeypatch.setattr(adb_mod, "find_clash_window", lambda: None)
        monkeypatch.setattr(adb_mod, "ensure_foreground", lambda _h: True)
        monkeypatch.setattr(adb_mod, "win32_click", lambda x, y: clicks.append((x, y)))
        assert ctrl.play_card(0, 8, 22) is True
        assert len(clicks) == 2
