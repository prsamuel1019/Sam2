"""Tests for Phase 3 & 4: Vision extractor, ADB dry-run controller, and FastAPI dashboard."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.dashboard.app import app
from src.env.state_encoder import ARENA_H, ARENA_W, GRID_CHANNELS, NUM_TILES, SCALAR_DIM
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration
from src.live.vision_extractor import VisionStateExtractor


def test_vision_extractor_on_synthetic_frame():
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


def test_adb_controller_dry_run():
    calib = EmulatorCalibration()
    ctrl = ADBController(calib, dry_run=True, min_action_interval=0.0)
    assert ctrl.connect()
    assert ctrl.play_card(0, 9, 20)
    assert not ctrl.play_card(4, 0, 0)  # WAIT does not click


def test_dashboard_endpoints():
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

    assert 'role="tablist"' in res_index.text
    assert 'role="progressbar"' in res_index.text
    assert 'skip-link' in res_index.text


def test_security_controls_and_ws_origin():
    bad_calib = EmulatorCalibration(adb_serial="127.0.0.1:5555;rm -rf /")
    with pytest.raises(ValueError, match="Invalid ADB serial format"):
        ADBController(bad_calib, dry_run=True)

    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/battle?mode=sim", headers={"origin": "https://evil.example"}):
            pass


def test_grayscale_card_timeout_and_cooldown():
    calib = EmulatorCalibration()
    extractor = VisionStateExtractor(calib)
    frame = np.zeros((960, 540, 3), dtype=np.uint8)
    # Paint vivid color in slot 0, grayscale in slot 1..3
    sx1, sy1, sx2, sy2 = [int(v * d) for v, d in zip(calib.hand_slots_norm[0], (540, 960, 540, 960))]
    frame[sy1:sy2, sx1:sx2] = (30, 180, 240)
    for idx in (1, 2, 3):
        gx1, gy1, gx2, gy2 = [int(v * d) for v, d in zip(calib.hand_slots_norm[idx], (540, 960, 540, 960))]
        frame[gy1:gy2, gx1:gx2] = (110, 110, 110)

    ready = extractor.read_card_readiness(frame, now_ts=10.0)
    assert ready[0] is True
    assert ready[1] is False and ready[2] is False and ready[3] is False

    # Post-click cooldown blocks slot 0 immediately
    extractor.record_played_slot(0, now_ts=10.0, cooldown_s=1.8)
    assert extractor.read_card_readiness(frame, now_ts=10.5)[0] is False
    assert extractor.read_card_readiness(frame, now_ts=12.0)[0] is True
