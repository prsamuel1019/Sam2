"""Tests for dashboard HTTP API routes (/api/status, /api/cards, /api/deck, /api/capture_template)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.dashboard.app import app
from src.env.cards import PLAYER_DEFAULT_DECK


def test_index_status_and_cards(client: TestClient) -> None:
    """Verify dashboard root HTML, /api/status, and 110-card /api/cards endpoints return 200."""
    assert "Clash Royale" in client.get("/").text
    status_data = client.get("/api/status").json()
    assert status_data["param_count"] < 10_000_000
    cards_data = client.get("/api/cards").json()
    assert cards_data["count"] == 110
    assert len(cards_data["default_deck"]) == 8


def test_status_returns_200_on_non_windows(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GET /api/status returns 200 with detected_window=None on Linux."""
    monkeypatch.setattr(sys, "platform", "linux")
    res = client.get("/api/status")
    assert res.status_code == 200
    assert res.json()["detected_window"] is None


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"deck": ["Knight"]}, 422),
        ({"deck": ["FakeCard"] * 8}, 400),
        ({"deck": list(reversed(PLAYER_DEFAULT_DECK))}, 200),
    ],
)
def test_api_deck_validation(client: TestClient, payload: dict[str, list[str]], expected_status: int) -> None:
    """Verify /api/deck validates deck size, card names, and persists valid decks."""
    res = client.post("/api/deck", json=payload)
    assert res.status_code == expected_status
    if expected_status == 200:
        assert client.get("/api/cards").json()["active_deck"] == payload["deck"]


@pytest.mark.parametrize(
    ("payload", "expected_status"),
    [
        ({"slot": 9, "card_name": "Knight"}, 422),
        ({"slot": 0, "card_name": "UnknownCard"}, 400),
    ],
)
def test_capture_template_input_validation(
    client: TestClient, payload: dict[str, object], expected_status: int
) -> None:
    """Verify /api/capture_template rejects out-of-range slots and unknown cards."""
    assert client.post("/api/capture_template", json=payload).status_code == expected_status


def test_capture_template_no_error_leak_and_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify /api/capture_template hides internal errors and saves valid templates."""

    class BrokenCap:
        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
            raise ValueError("INTERNAL_SECRET_DIAGNOSTIC_PATH")

        def close(self) -> None:
            pass

    monkeypatch.setattr("src.dashboard.routes.ScreenCapture", BrokenCap)
    res_err = client.post("/api/capture_template", json={"slot": 0, "card_name": "Knight"})
    assert res_err.status_code == 400
    assert "INTERNAL_SECRET_DIAGNOSTIC_PATH" not in res_err.text

    class GoodCap(BrokenCap):
        def grab_bgr(self, crop_playfield: bool = True) -> np.ndarray:
            return np.full((960, 540, 3), 128, dtype=np.uint8)

    monkeypatch.setattr("src.dashboard.routes.ScreenCapture", GoodCap)
    monkeypatch.setattr(app.state, "template_dir", tmp_path)
    res_ok = client.post("/api/capture_template", json={"slot": 0, "card_name": "Knight"})
    assert res_ok.status_code == 200
    assert res_ok.json()["saved"] == "Knight.png"
