"""Tests for Phase 3 & 4: Vision extractor, ADB dry-run controller, and FastAPI dashboard."""

import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.dashboard.app import app
from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.cr_sim import OPPONENT_MODES, ClashRoyaleSimEnv
from src.env.state_encoder import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration
from src.live.vision_extractor import VisionStateExtractor


def test_vision_extractor_on_synthetic_frame() -> None:
    calib = EmulatorCalibration()
    extractor = VisionStateExtractor(calib)

    # Create synthetic BGR frame matching calibration window_rect (540x960)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    # Paint a magenta elixir bar (~50% full)
    ex1, ey1, ex2, ey2 = int(0.24 * 540), int(0.945 * 960), int(0.59 * 540), int(0.975 * 960)
    frame[ey1:ey2, ex1:ex2] = (230, 50, 220)  # BGR purple/magenta
    # Paint a blue friendly HP bar and red enemy HP bar in arena
    frame[600:606, 200:240] = (240, 120, 20)  # Blue BGR
    frame[300:306, 320:360] = (20, 30, 240)   # Red BGR

    obs = extractor.frame_to_observation(frame)
    assert obs["grid"].shape == (GRID_CHANNELS, ARENA_H, ARENA_W)
    assert obs["scalars"].shape == (SCALAR_DIM,)
    assert obs["card_mask"].shape == (5,)
    assert obs["tile_mask"].shape == (5, NUM_TILES)
    assert 3.5 <= obs["elixir"] <= 6.5
    assert len(obs["units"]) >= 2


def test_adb_controller_dry_run() -> None:
    calib = EmulatorCalibration()
    ctrl = ADBController(calib, dry_run=True, min_action_interval=0.0)
    assert ctrl.connect()
    assert ctrl.play_card(0, 9, 20)
    assert not ctrl.play_card(4, 0, 0)  # WAIT does not click


def test_dashboard_endpoints() -> None:
    client = TestClient(app)
    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "Clash Royale" in res_index.text

    res_status = client.get("/api/status")
    assert res_status.status_code == 200
    data = res_status.json()
    assert data["param_count"] < 10_000_000

    res_cards = client.get("/api/cards")
    assert res_cards.status_code == 200
    cards_data = res_cards.json()
    assert cards_data["count"] == 110
    assert len(cards_data["default_deck"]) == 8

    # Widescreen 1920x1080 window auto-crops centered 9:16 playfield
    from src.live.calibration import compute_playfield_rect

    x0, y0, pw, ph = compute_playfield_rect(1920, 1080)
    assert ph == 1080 and 605 <= pw <= 610 and x0 > 600

    # Security headers & accessibility landmarks
    assert res_index.headers.get("x-content-type-options") == "nosniff"
    assert res_index.headers.get("x-frame-options") == "DENY"
    assert res_index.headers.get("cross-origin-opener-policy") == "same-origin"
    assert res_index.headers.get("cross-origin-resource-policy") == "same-origin"
    assert res_index.headers.get("permissions-policy") == "camera=(), geolocation=(), microphone=()"
    assert res_index.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
    csp = res_index.headers.get("content-security-policy", "")
    assert "unsafe-inline" not in csp
    assert "object-src 'none'" in csp

    res_css = client.get("/static/styles.css")
    res_js = client.get("/static/app.js")
    assert res_css.status_code == 200
    assert res_js.status_code == 200
    assert res_css.headers.get("cache-control") == "public, max-age=3600"

    assert 'role="tablist"' in res_index.text
    assert 'role="progressbar"' in res_index.text
    assert 'skip-link' in res_index.text


def test_security_controls_and_ws_origin() -> None:
    bad_calib = EmulatorCalibration(adb_serial="127.0.0.1:5555;rm -rf /")
    with pytest.raises(ValueError, match="Invalid ADB serial format"):
        ADBController(bad_calib, dry_run=True)

    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/battle?mode=sim", headers={"origin": "https://evil.example"}):
            pass


def test_grayscale_card_timeout_and_cooldown() -> None:
    calib = EmulatorCalibration()
    extractor = VisionStateExtractor(calib)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    # Paint vivid color in slot 0, grayscale in slot 1..3
    sx1, sy1, sx2, sy2 = [int(v * d) for v, d in zip(calib.hand_slots_norm[0], (540, 960, 540, 960), strict=True)]
    frame[sy1:sy2, sx1:sx2] = (30, 180, 240)
    for idx in (1, 2, 3):
        gx1, gy1, gx2, gy2 = [
            int(v * d) for v, d in zip(calib.hand_slots_norm[idx], (540, 960, 540, 960), strict=True)
        ]
        frame[gy1:gy2, gx1:gx2] = (110, 110, 110)

    ready = extractor.read_card_readiness(frame, now_ts=10.0)
    assert ready[0] is True
    assert ready[1] is False and ready[2] is False and ready[3] is False

    # Post-click cooldown blocks slot 0 immediately
    extractor.record_played_slot(0, now_ts=10.0, cooldown_s=1.8)
    assert extractor.read_card_readiness(frame, now_ts=10.5)[0] is False
    assert extractor.read_card_readiness(frame, now_ts=12.0)[0] is True


def test_ui_opponent_options_match_sim_and_reach_env(monkeypatch: pytest.MonkeyPatch) -> None:
    index_html = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    select_match = re.search(r'<select id="oppSelect">(.*?)</select>', index_html, flags=re.DOTALL)
    assert select_match is not None
    ui_options = re.findall(r'<option value="([^"]+)">', select_match.group(1))
    assert len(ui_options) >= 4

    seen_modes: list[str] = []

    class SpySimEnv(ClashRoyaleSimEnv):
        def __init__(self, *args, **kwargs):
            seen_modes.append(kwargs.get("opponent_mode", ""))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("src.dashboard.app.ClashRoyaleSimEnv", SpySimEnv)
    client = TestClient(app)

    for opt in ui_options:
        assert opt in OPPONENT_MODES
        with client.websocket_connect(f"/ws/battle?mode=sim&opponent={opt}&speed=4.0") as ws:
            msg = ws.receive_json()
            assert msg["mode"] == "sim"
        assert seen_modes[-1] == opt

    with client.websocket_connect("/ws/battle?mode=sim&opponent=bogus_mode&speed=4.0") as ws:
        ws.receive_json()
    assert seen_modes[-1] == "curriculum"


def test_api_deck_and_capture_validation_and_headers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = TestClient(app)

    # Non-HTML API route keeps full strict security headers without unsafe-inline
    res_cards = client.get("/api/cards")
    assert res_cards.status_code == 200
    csp = res_cards.headers.get("content-security-policy", "")
    assert csp and "unsafe-inline" not in csp
    assert res_cards.headers.get("cross-origin-opener-policy") == "same-origin"
    assert res_cards.headers.get("cross-origin-resource-policy") == "same-origin"
    assert res_cards.headers.get("permissions-policy") == "camera=(), geolocation=(), microphone=()"

    # /api/deck validation: wrong length -> 422, unknown card -> 400, valid -> 200 & persisted
    assert client.post("/api/deck", json={"deck": ["Knight"]}).status_code == 422
    assert client.post("/api/deck", json={"deck": ["FakeCard"] * 8}).status_code == 400

    custom_deck = list(reversed(PLAYER_DEFAULT_DECK))
    try:
        res_ok = client.post("/api/deck", json={"deck": custom_deck})
        assert res_ok.status_code == 200
        assert res_ok.json()["active_deck"] == custom_deck
        assert client.get("/api/cards").json()["active_deck"] == custom_deck
    finally:
        client.post("/api/deck", json={"deck": PLAYER_DEFAULT_DECK})

    # /api/capture_template validation + no exception/traceback leak
    assert client.post("/api/capture_template", json={"slot": 9, "card_name": "Knight"}).status_code == 422
    assert client.post("/api/capture_template", json={"slot": 0, "card_name": "UnknownCard"}).status_code == 400

    class BrokenCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
            raise ValueError("INTERNAL_SECRET_DIAGNOSTIC_PATH")

        def close(self) -> None:
            pass

    monkeypatch.setattr("src.dashboard.app.ScreenCapture", BrokenCapture)
    res_err = client.post("/api/capture_template", json={"slot": 0, "card_name": "Knight"})
    assert res_err.status_code == 400
    assert "INTERNAL_SECRET_DIAGNOSTIC_PATH" not in res_err.text
    assert "Traceback" not in res_err.text

    # Capture template success path
    class GoodCapture:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
            return np.full((960, 540, 3), 128, dtype=np.uint8)

        def close(self) -> None:
            pass

    monkeypatch.setattr("src.dashboard.app.ScreenCapture", GoodCapture)
    monkeypatch.setattr("src.dashboard.app.TEMPLATE_DIR", tmp_path)
    res_saved = client.post("/api/capture_template", json={"slot": 0, "card_name": "Knight"})
    assert res_saved.status_code == 200
    assert res_saved.json()["saved"] == "Knight.png"


def test_ws_fallback_autoplay_and_malformed_json(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(app)

    # Invalid mode falls back cleanly to sim
    with client.websocket_connect("/ws/battle?mode=invalid_mode&speed=4.0") as ws:
        msg = ws.receive_json()
        assert msg["mode"] == "sim"

    # Malformed JSON triggers clean closure/termination without crashing server
    with client.websocket_connect("/ws/battle?mode=sim&speed=4.0") as ws:
        ws.send_text("{not-valid-json")
        msg = ws.receive_json()
        assert msg["mode"] == "sim"

    # Real mode set_autoplay toggle
    class DummyCap:
        def __init__(self, *args, **kwargs) -> None:
            self.last_window_info = {"title": "Clash Royale", "left": 0, "top": 0, "width": 540, "height": 960}

        def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
            frame = np.zeros((960, 540, 3), dtype=np.uint8)
            # Paint full elixir bar & vivid slot 0 so model can take a real action
            ex1, ey1, ex2, ey2 = int(0.27 * 540), int(0.955 * 960), int(0.94 * 540), int(0.988 * 960)
            frame[ey1:ey2, ex1:ex2] = (230, 50, 220)
            sx1, sy1, sx2, sy2 = int(0.23 * 540), int(0.815 * 960), int(0.39 * 540), int(0.935 * 960)
            frame[sy1:sy2, sx1:sx2] = (40, 190, 240)
            return frame

        def close(self) -> None:
            pass

    monkeypatch.setattr("src.dashboard.app.ScreenCapture", DummyCap)
    monkeypatch.setattr("src.dashboard.app.ADBController.play_card", lambda *_a: True)
    monkeypatch.setattr(
        "src.dashboard.app._infer_step",
        lambda *_a: (
            0,
            8,
            22,
            1.5,
            {
                "card_probs": torch.tensor([[0.8, 0.05, 0.05, 0.05, 0.05]]),
                "preview_heatmap": torch.zeros((32, 18)),
            },
        ),
    )
    monkeypatch.setattr("src.dashboard.app.ACTIVE_DECK", list(reversed(PLAYER_DEFAULT_DECK)))
    with client.websocket_connect("/ws/battle?mode=real&dry_run=true") as ws:
        msg1 = ws.receive_json()
        assert msg1["mode"] == "real"
        assert msg1["auto_play"] is False
        ws.send_json({"action": "set_autoplay", "enabled": True})
        toggled = False
        for _ in range(5):
            m = ws.receive_json()
            if m["auto_play"]:
                toggled = True
                break
        assert toggled


def test_static_security_and_a11y_smoke() -> None:
    index_html = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    # Zero inline <style>, inline <script> body, or inline event handlers (on*=)
    assert "<style" not in index_html.lower()
    inline_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", index_html, flags=re.IGNORECASE)
    assert not inline_scripts
    assert not re.search(r"\son[a-z]+\s*=", index_html, flags=re.IGNORECASE)

    # Every role="tab" references an existing role="tabpanel"
    tab_controls = re.findall(r'role="tab"[^>]*aria-controls="([^"]+)"', index_html)
    panel_ids = re.findall(r'id="([^"]+)"[^>]*role="tabpanel"', index_html)
    assert len(tab_controls) == 2
    assert set(tab_controls) == set(panel_ids)


def test_adb_controller_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.live import adb_controller as adb_mod

    orig_resolver = adb_mod._resolve_adb_path
    calib = EmulatorCalibration()
    ctrl = ADBController(calib, dry_run=False, min_action_interval=10.0, input_mode="adb")
    calls: list[list[str]] = []

    monkeypatch.setattr(adb_mod, "_resolve_adb_path", lambda: "/usr/bin/adb")
    monkeypatch.setattr(
        adb_mod.subprocess,
        "run",
        lambda cmd, **kwargs: (calls.append(cmd), types.SimpleNamespace(returncode=0))[1],
    )

    assert ctrl.connect() is True
    assert not ctrl.play_card(4, 0, 0)
    assert not ctrl.play_card(0, 99, 0)
    assert ctrl.play_card(0, 8, 22) is True
    # Cooldown prevents immediate second click
    assert ctrl.play_card(1, 8, 22) is False
    assert len(calls) == 3

    # Platform-independent non-Win32 guard: win32 input returns False on non-Windows
    orig_platform = sys.platform
    monkeypatch.setattr(adb_mod.sys, "platform", "linux")
    win_ctrl = ADBController(calib, dry_run=False, min_action_interval=0.0, input_mode="win32")
    assert win_ctrl.play_card(0, 8, 22) is False
    assert adb_mod._ensure_foreground(123) is True
    adb_mod._win32_click(10, 10)  # no-op outside win32

    if orig_platform == "win32":
        monkeypatch.setattr(adb_mod.sys, "platform", "win32")
        assert win_ctrl._playfield_origin(None) == (60, 40, 540, 960, None)
        px0, py0, pw, ph, hwnd = win_ctrl._playfield_origin(
            {"left": 100, "top": 50, "width": 1920, "height": 1080, "hwnd": 123}
        )
        assert hwnd == 123 and ph == 1080 and px0 > 100
        clicks: list[tuple[int, int]] = []
        monkeypatch.setattr(adb_mod.ctypes.windll.user32, "GetAsyncKeyState", lambda _vk: 0)
        monkeypatch.setattr(adb_mod, "find_clash_window", lambda: None)
        monkeypatch.setattr(adb_mod, "_ensure_foreground", lambda _h: True)
        monkeypatch.setattr(adb_mod, "_win32_click", lambda x, y: clicks.append((x, y)))
        assert win_ctrl.play_card(0, 8, 22) is True
        assert len(clicks) == 2

    # ADB non-zero return code branch
    monkeypatch.setattr(
        adb_mod.subprocess,
        "run",
        lambda cmd, **kwargs: types.SimpleNamespace(returncode=1),
    )
    assert ctrl.connect() is False

    # Missing adb binary check using original resolver
    monkeypatch.setattr(adb_mod.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError):
        orig_resolver()


def test_non_windows_status_and_platform_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.live import calibrate_window, calibration

    monkeypatch.setattr(calibration.sys, "platform", "linux")
    monkeypatch.setattr(calibrate_window.sys, "platform", "linux")
    assert calibration.find_clash_window() is None
    assert calibrate_window.find_game_window() is None

    client = TestClient(app)
    res = client.get("/api/status")
    assert res.status_code == 200
    assert res.json()["detected_window"] is None


def test_post_content_length_and_size_guards() -> None:
    client = TestClient(app)
    # Streaming chunked generator omits Content-Length -> 411
    res_no_len = client.post("/api/deck", content=iter([b'{"deck": []}']), headers={"Content-Type": "application/json"})
    assert res_no_len.status_code == 411

    # Oversized POST body -> 413
    big_body = b'{"deck": ["' + b"A" * 9000 + b'"]}'
    res_big = client.post("/api/deck", content=big_body, headers={"Content-Type": "application/json"})
    assert res_big.status_code == 413


def test_screen_capture_and_calibrate_window_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import cv2

    from src.live import calibrate_window, screen_capture

    with pytest.raises(ValueError, match="Invalid ADB serial"):
        screen_capture.ScreenCapture(EmulatorCalibration(adb_serial="bad;serial"))

    calib = EmulatorCalibration()
    # ADB screencap success & fallback & missing adb
    adb_cap = screen_capture.ScreenCapture(calib, use_adb_screencap=True, auto_detect_window=False)
    sample = np.full((64, 36, 3), 90, dtype=np.uint8)
    ok, png_buf = cv2.imencode(".png", sample)
    assert ok
    monkeypatch.setattr(screen_capture.shutil, "which", lambda _name: "/usr/bin/adb")
    monkeypatch.setattr(
        screen_capture.subprocess,
        "run",
        lambda cmd, **kwargs: types.SimpleNamespace(returncode=0, stdout=png_buf.tobytes()),
    )
    decoded = adb_cap.grab_bgr()
    assert decoded.shape == (64, 36, 3)

    monkeypatch.setattr(
        screen_capture.subprocess,
        "run",
        lambda cmd, **kwargs: types.SimpleNamespace(returncode=1, stdout=b""),
    )
    fallback = adb_cap.grab_bgr()
    assert fallback.shape == (calib.adb_height, calib.adb_width, 3)

    monkeypatch.setattr(screen_capture.shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError):
        adb_cap.grab_bgr()

    # Window capture with auto_detect_window + mss stub + ImageGrab fallback
    class DummyMSS:
        def __init__(self) -> None:
            self.closed = False

        def grab(self, mon: dict[str, int]) -> np.ndarray:
            return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(screen_capture, "mss", types.SimpleNamespace(mss=DummyMSS))
    monkeypatch.setattr(
        screen_capture,
        "find_clash_window",
        lambda: {"left": 0, "top": 0, "width": 1920, "height": 1080, "title": "Clash Royale"},
    )
    win_cap = screen_capture.ScreenCapture(calib, use_adb_screencap=False, auto_detect_window=True)
    cropped = win_cap.grab_bgr(crop_playfield=True)
    assert cropped.shape[0] == 1080 and 605 <= cropped.shape[1] <= 610
    win_cap.close()

    # ImageGrab fallback when mss is None
    monkeypatch.setattr(screen_capture, "mss", None)
    monkeypatch.setattr(
        screen_capture.ImageGrab,
        "grab",
        lambda bbox: np.zeros((bbox[3] - bbox[1], bbox[2] - bbox[0], 3), dtype=np.uint8),
    )
    ig_cap = screen_capture.ScreenCapture(EmulatorCalibration(), use_adb_screencap=False, auto_detect_window=False)
    assert ig_cap.grab_bgr(crop_playfield=False).shape == (960, 540, 3)

    # calibrate_window.main smoke test (both found & missing window) + calibration save/load
    calib_file = tmp_path / "calib.json"
    EmulatorCalibration(adb_serial="127.0.0.1:5555").save(calib_file)
    loaded_calib = EmulatorCalibration.load(calib_file)
    assert loaded_calib.adb_serial == "127.0.0.1:5555"
    missing_calib = EmulatorCalibration.load(tmp_path / "missing_calib.json")
    assert missing_calib.window_rect == (60, 40, 540, 960)

    preview_path = tmp_path / "preview.png"
    monkeypatch.setattr(calibrate_window, "DEFAULT_CALIB_PATH", tmp_path / "calib.json")
    monkeypatch.setattr(
        calibrate_window, "find_game_window", lambda: ("Clash Royale", (10, 20, 540, 960))
    )
    monkeypatch.setattr(calibrate_window, "ScreenCapture", lambda _c: ig_cap)
    monkeypatch.setattr(sys, "argv", ["calibrate_window", "--save-preview", str(preview_path)])
    calibrate_window.main()
    assert preview_path.exists()

    monkeypatch.setattr(calibrate_window, "find_game_window", lambda: None)
    calibrate_window.main()


def test_auto_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.live import auto_launcher

    orig_is_port_open = auto_launcher.is_port_open
    monkeypatch.setattr(auto_launcher, "is_port_open", lambda _h="127.0.0.1", _p=8000: True)

    class FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True

    fake_proc = FakeProc(4321)
    conn = types.SimpleNamespace(laddr=types.SimpleNamespace(port=8000), pid=4321)
    monkeypatch.setattr(auto_launcher.psutil, "net_connections", lambda kind="tcp": [conn])
    monkeypatch.setattr(auto_launcher.psutil, "Process", lambda _pid: fake_proc)

    popen_calls: list[list[str]] = []

    class DummyPopen:
        def __init__(self, cmd: list[str], **_kwargs) -> None:
            popen_calls.append(cmd)

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(auto_launcher.subprocess, "Popen", DummyPopen)

    with pytest.raises(ValueError, match="Port must be"):
        auto_launcher.ensure_dashboard_running(port=0)

    assert auto_launcher.ensure_dashboard_running(port=8000, force_restart=False) is None
    proc = auto_launcher.ensure_dashboard_running(port=8000, force_restart=True)
    assert proc is not None and fake_proc.terminated is True

    with pytest.raises(ValueError, match="non-local"):
        auto_launcher.open_chrome_dashboard("https://evil.example")

    opened_urls: list[str] = []
    monkeypatch.setattr(auto_launcher.Path, "exists", lambda _self: False)
    monkeypatch.setattr(auto_launcher.webbrowser, "open", lambda u: opened_urls.append(u))
    auto_launcher.open_chrome_dashboard("http://127.0.0.1:8000/?mode=real")
    assert opened_urls == ["http://127.0.0.1:8000/?mode=real"]

    monkeypatch.setattr(auto_launcher.Path, "exists", lambda _self: True)
    auto_launcher.open_chrome_dashboard("http://127.0.0.1:8000/?mode=real")

    assert orig_is_port_open("127.0.0.1", 65432) in (True, False)

    monkeypatch.setattr(sys, "argv", ["auto_launcher", "--port", "8000"])
    auto_launcher.main()
    assert len(popen_calls) >= 2
