"""Cross-platform tests for Win32 helpers, ADB Win32 branch, safe_proc, and launcher."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

from src.live import auto_launcher, safe_proc, win32
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration, detect_playfield_rect


def _make_fake_user32() -> SimpleNamespace:
    """Build a fake user32 namespace matching title-reader signatures."""

    def get_text(_hwnd: int, buf: ctypes.Array[ctypes.c_wchar], _n: int) -> int:
        buf.value = "Clash Royale"
        return 12

    return SimpleNamespace(
        SetProcessDPIAware=lambda: 1,
        GetWindowTextLengthW=lambda _h: 12,
        GetWindowTextW=get_text,
    )


def test_win32_helpers_and_dpi(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise win32.py priority, title reader, DPI awareness, and non-win32 guard."""
    assert win32._window_priority("Clash Royale") == 0
    assert win32._window_priority("Google Play Games") == 1
    assert win32._window_priority("BlueStacks App Player") == 2
    assert win32._window_priority("Notepad") == -1
    assert win32._read_window_title(_make_fake_user32(), 101) == "Clash Royale"

    monkeypatch.setattr(sys, "platform", "linux")
    assert win32.find_clash_window() is None
    assert win32.find_game_window() is None
    assert win32.is_left_mouse_down() is False
    assert win32.ensure_foreground(None) is True
    win32.win32_click(0, 0)
    win32.enable_dpi_awareness()

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(
            shcore=SimpleNamespace(SetProcessDpiAwareness=lambda _v: 0),
            user32=SimpleNamespace(
                **_make_fake_user32().__dict__,
                GetAsyncKeyState=lambda _vk: 0,
                IsIconic=lambda _h: 0,
                GetForegroundWindow=lambda: 999,
                GetWindowThreadProcessId=lambda _h, _p: 222,
                AttachThreadInput=lambda _a, _b, _f: 1,
                AllowSetForegroundWindow=lambda _a: 1,
                BringWindowToTop=lambda _h: 1,
                SetForegroundWindow=lambda _h: 1,
                SetCursorPos=lambda _x, _y: 1,
                SendInput=lambda _n, _p, _sz: 1,
            ),
            kernel32=SimpleNamespace(GetCurrentThreadId=lambda: 111),
        ),
        raising=False,
    )
    win32.enable_dpi_awareness()
    assert win32.is_left_mouse_down() is False
    assert win32.ensure_foreground(101) is True
    win32.win32_click(100, 200)


def test_adb_win32_branch_and_safe_proc_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ADBController Win32 click bounds and safe_proc TimeoutExpired/arg checks."""
    calib = EmulatorCalibration()
    ctrl = ADBController(calib, dry_run=False, input_mode="win32")
    ctrl.detected_playfield = (0, 0, 540, 960)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("src.live.adb_controller.is_left_mouse_down", lambda: False)
    monkeypatch.setattr(
        "src.live.adb_controller.find_clash_window",
        lambda: {"left": 0, "top": 0, "width": 540, "height": 960, "title": "CR", "hwnd": 101, "is_adb": False},
    )
    monkeypatch.setattr("src.live.adb_controller.ensure_foreground", lambda _hwnd: True)
    clicks: list[tuple[int, int]] = []
    monkeypatch.setattr("src.live.adb_controller.win32_click", lambda x, y: clicks.append((x, y)))

    assert ctrl.play_card(0, 9, 20) is True
    assert len(clicks) == 2
    ctrl.detected_playfield = (1000, 1000, 540, 960)
    assert ctrl._click_win32(0, 9, 20) is False

    with pytest.raises(ValueError, match="Unsafe subprocess argument"):
        safe_proc.run_fixed(["adb", "bad;arg"])
    with pytest.raises(ValueError, match="Unsafe subprocess argument"):
        safe_proc.popen_fixed(["adb", "bad;arg"])

    def _raise_timeout(*_a: object, **_kw: object) -> None:
        raise subprocess.TimeoutExpired(cmd=["adb"], timeout=1.0)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    with pytest.raises(safe_proc.SubprocessError):
        safe_proc.run_fixed(["adb", "devices"])


def test_terminate_port_listeners_filters_non_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _terminate_port_listeners only terminates confirmed uvicorn dashboard processes."""
    killed: list[int] = []

    class FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def cmdline(self) -> list[str]:
            if self.pid == 11:
                return ["python", "-m", "uvicorn", "src.dashboard.app:app"]
            if self.pid == 12:
                return ["python", "other.py"]
            if self.pid == 15:
                raise psutil.NoSuchProcess(self.pid)
            raise psutil.AccessDenied(self.pid)

        def terminate(self) -> None:
            killed.append(self.pid)

    conns_ok = [
        SimpleNamespace(laddr=SimpleNamespace(port=8000), pid=11),
        SimpleNamespace(laddr=SimpleNamespace(port=8000), pid=15),
        SimpleNamespace(laddr=SimpleNamespace(port=9000), pid=14),
    ]
    monkeypatch.setattr(psutil, "net_connections", lambda **_kw: conns_ok)
    monkeypatch.setattr(psutil, "Process", FakeProc)
    auto_launcher._terminate_port_listeners(8000)
    assert killed == [11]

    for bad_pid, msg in ((12, "non-dashboard"), (13, "Access denied")):
        monkeypatch.setattr(
            psutil,
            "net_connections",
            lambda p=bad_pid, **_kw: [SimpleNamespace(laddr=SimpleNamespace(port=8000), pid=p)],
        )
        with pytest.raises(RuntimeError, match=msg):
            auto_launcher._terminate_port_listeners(8000)


def test_ensure_dashboard_running_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ensure_dashboard_running starts uvicorn via popen_fixed when port is free."""
    calls = {"popen": 0, "port_checks": 0}

    def fake_port(_host: str = "127.0.0.1", _port: int = 8000) -> bool:
        calls["port_checks"] += 1
        return calls["port_checks"] >= 2

    monkeypatch.setattr(auto_launcher, "is_port_open", fake_port)
    monkeypatch.setattr(
        auto_launcher, "popen_fixed", lambda *_a, **_kw: calls.__setitem__("popen", 1) or SimpleNamespace()
    )
    monkeypatch.setattr(auto_launcher.time, "sleep", lambda _s: None)
    assert auto_launcher.ensure_dashboard_running(port=8000, force_restart=False) is not None
    assert calls["popen"] == 1

    with pytest.raises(ValueError, match="Port must be"):
        auto_launcher.ensure_dashboard_running(port=0)
    with pytest.raises(ValueError, match="non-local"):
        auto_launcher.open_chrome_dashboard("https://example.com")

    monkeypatch.setattr(auto_launcher, "find_clash_window", lambda: {"title": "Clash Royale", "hwnd": 1})
    opened: list[str] = []
    monkeypatch.setattr(auto_launcher, "open_chrome_dashboard", opened.append)

    def _stop_loop(_sec: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(auto_launcher.time, "sleep", _stop_loop)
    auto_launcher._watch_for_window("http://127.0.0.1:8000")
    assert opened == ["http://127.0.0.1:8000"]


def test_adb_connect_and_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ADBController connect success/failure and missing adb executable handling."""
    calib = EmulatorCalibration()
    ctrl = ADBController(calib, dry_run=False, input_mode="adb")
    monkeypatch.setattr("src.live.adb_controller.shutil.which", lambda _n: None)
    assert ctrl.connect() is False

    monkeypatch.setattr("src.live.adb_controller.shutil.which", lambda _n: "adb")
    monkeypatch.setattr(
        "src.live.adb_controller.run_fixed", lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="connected")
    )
    assert ctrl.connect() is True


def test_detect_playfield_rect_edge_cases() -> None:
    """Verify detect_playfield_rect handles portrait, wide, and black frames cleanly."""
    black = np.zeros((720, 1280, 3), dtype=np.uint8)
    x, y, w, h = detect_playfield_rect(black)
    assert w > 0
    assert h > 0
    assert x >= 0
    assert y >= 0

    portrait = np.full((960, 400, 3), 200, dtype=np.uint8)
    px, py, pw, ph = detect_playfield_rect(portrait)
    assert pw == 400
    assert ph <= 960
    assert px == 0
    assert py >= 0


def test_auto_launcher_main_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify auto_launcher.main parses args, opens Chrome, and returns 0."""
    monkeypatch.setattr(auto_launcher, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(auto_launcher, "ensure_dashboard_running", lambda *_a, **_kw: None)
    opened: list[str] = []
    monkeypatch.setattr(auto_launcher, "open_chrome_dashboard", opened.append)
    assert auto_launcher.main(["--port", "8010"]) == 0
    assert opened == ["http://127.0.0.1:8010/?mode=real"]
