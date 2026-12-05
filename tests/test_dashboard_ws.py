"""Tests for dashboard WebSocket /ws/battle streaming and opponent routing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from src.dashboard.frames import StepInference
from src.dashboard.security import CSRF_TOKEN
from src.env.sim import OPPONENT_MODES, ClashRoyaleSimEnv

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


def test_ui_opponent_options_reach_sim_unchanged(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify every #oppSelect option in index.html is in OPPONENT_MODES and reaches ClashRoyaleSimEnv."""
    html = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    select_match = re.search(r'<select id="oppSelect">(.*?)</select>', html, flags=re.DOTALL)
    assert select_match is not None
    ui_options = re.findall(r'<option value="([^"]+)">', select_match.group(1))
    seen_modes: list[str] = []

    class SpySimEnv(ClashRoyaleSimEnv):
        def __init__(self, *args: object, **kwargs: object) -> None:
            seen_modes.append(str(kwargs.get("opponent_mode", "")))
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("src.dashboard.streaming.ClashRoyaleSimEnv", SpySimEnv)
    for opt in [*ui_options, "bogus_mode"]:
        with client.websocket_connect(
            f"/ws/battle?mode=sim&opponent={opt}&speed=4.0",
            headers={"host": "127.0.0.1:8000"},
        ) as ws:
            assert ws.receive_json()["mode"] == "sim"
    assert all(opt in OPPONENT_MODES for opt in ui_options)
    assert seen_modes == [*ui_options, "curriculum"]


@pytest.mark.parametrize("bad_mode", ["invalid_mode", "xss", ""])
def test_ws_invalid_mode_falls_back_to_sim(client: TestClient, bad_mode: str) -> None:
    """Verify unknown WebSocket mode query params fall back cleanly to sim mode."""
    with client.websocket_connect(
        f"/ws/battle?mode={bad_mode}&speed=4.0",
        headers={"host": "127.0.0.1:8000"},
    ) as ws:
        assert ws.receive_json()["mode"] == "sim"


def test_ws_malformed_json_closes_listener_cleanly(client: TestClient) -> None:
    """Verify malformed JSON control frames do not crash the streaming endpoint."""
    with client.websocket_connect("/ws/battle?mode=sim&speed=4.0", headers={"host": "127.0.0.1:8000"}) as ws:
        ws.send_text("{not-valid-json")
        assert ws.receive_json()["mode"] == "sim"


def test_ws_real_mode_autoplay_toggle(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify set_autoplay WebSocket command toggles real-mode auto_play state."""

    class DummyCap:
        def __init__(self, *_a: object, **_kw: object) -> None:
            self.last_window_info = {"title": "Clash Royale", "left": 0, "top": 0, "width": 540, "height": 960}

        def grab_bgr(self, **_kw: object) -> np.ndarray:
            return np.zeros((960, 540, 3), dtype=np.uint8)

        def close(self) -> None:
            pass

    monkeypatch.setenv("ALLOW_LIVE_CONTROL", "1")
    monkeypatch.setattr("src.dashboard.streaming.ScreenCapture", DummyCap)
    monkeypatch.setattr("src.dashboard.streaming.ADBController.play_card", lambda *_a: True)
    monkeypatch.setattr(
        "src.dashboard.streaming.infer_step",
        lambda *_a: StepInference(0, 8, 22, 1.5, [0.8, 0.05, 0.05, 0.05, 0.05], [[0.0] * 18 for _ in range(32)]),
    )
    with client.websocket_connect(
        "/ws/battle?mode=real&dry_run=true",
        headers={"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"},
    ) as ws:
        assert ws.receive_json()["auto_play"] is False
        ws.send_json({"action": "set_autoplay", "enabled": True, "csrf_token": CSRF_TOKEN})
        assert any(ws.receive_json()["auto_play"] for _ in range(5))
