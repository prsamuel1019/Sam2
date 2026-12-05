"""Tests for dashboard HTTP API routes (/api/status, /api/cards, /api/deck, /api/capture_template)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from src.dashboard.app import app
from src.dashboard.frames import _live_unit_meta
from src.dashboard.model_loader import load_best_model
from src.dashboard.security import CSRF_TOKEN
from src.dashboard.state import get_template_dir
from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.state_encoder import UnitSnapshot
from src.model.policy_net import ClashPolicyNet

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


def test_index_status_and_cards(client: TestClient) -> None:
    """Verify dashboard root HTML, /api/status, and 110-card /api/cards endpoints return 200."""
    assert "Clash Royale" in client.get("/").text
    status_data = client.get("/api/status").json()
    assert status_data["param_count"] < 10_000_000
    cards_data = client.get("/api/cards").json()
    assert cards_data["count"] == 110
    assert len(cards_data["default_deck"]) == 8


def test_status_returns_200_on_non_windows(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GET /api/status returns 200 with window_detected=False on Linux."""
    monkeypatch.setattr(sys, "platform", "linux")
    res = client.get("/api/status")
    assert res.status_code == 200
    assert res.json()["window_detected"] is False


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
    res = client.post("/api/deck", json=payload, headers={"X-CSRF-Token": CSRF_TOKEN})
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
    assert (
        client.post(
            "/api/capture_template",
            json=payload,
            headers={"X-CSRF-Token": CSRF_TOKEN},
        ).status_code
        == expected_status
    )


def test_capture_template_no_error_leak_and_success(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify /api/capture_template hides internal errors and saves valid templates."""

    class BrokenCap:
        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def grab_bgr(self, **_kw: object) -> np.ndarray:
            raise ValueError("INTERNAL_SECRET_DIAGNOSTIC_PATH")

        def close(self) -> None:
            pass

    monkeypatch.setattr("src.dashboard.routes.ScreenCapture", BrokenCap)
    res_err = client.post(
        "/api/capture_template",
        json={"slot": 0, "card_name": "Knight"},
        headers={"X-CSRF-Token": CSRF_TOKEN},
    )
    assert res_err.status_code == 400
    assert "INTERNAL_SECRET_DIAGNOSTIC_PATH" not in res_err.text

    class GoodCap(BrokenCap):
        def grab_bgr(self, **_kw: object) -> np.ndarray:
            return np.full((960, 540, 3), 128, dtype=np.uint8)

    monkeypatch.setattr("src.dashboard.routes.ScreenCapture", GoodCap)
    monkeypatch.setattr(app.state, "template_dir", tmp_path)
    res_ok = client.post(
        "/api/capture_template",
        json={"slot": 0, "card_name": "Knight"},
        headers={"X-CSRF-Token": CSRF_TOKEN},
    )
    assert res_ok.status_code == 200
    assert res_ok.json()["saved"] == "Knight.png"


def test_load_best_model_no_and_with_checkpoint(tmp_path: Path) -> None:
    """Verify load_best_model falls back to blank model and loads priority checkpoints."""
    blank = load_best_model(tmp_path)
    assert blank.ckpt_name == "untrained_blank"
    assert blank.model.training is False

    net = ClashPolicyNet()
    torch.save({"model_state_dict": net.state_dict()}, tmp_path / "bc_best.pt")
    loaded = load_best_model(tmp_path)
    assert loaded.ckpt_name == "bc_best.pt"
    assert loaded.model.training is False


def test_live_unit_meta_labels() -> None:
    """Verify _live_unit_meta returns expected labels and roles across HP tiers."""
    assert _live_unit_meta(UnitSnapshot(team=0, x=5.0, y=5.0, hp=2000.0, max_hp=2000.0)) == ("Ally Tank", "tank")
    assert _live_unit_meta(UnitSnapshot(team=1, x=5.0, y=5.0, hp=2000.0, max_hp=2000.0)) == ("Enemy Tank", "tank")
    assert _live_unit_meta(UnitSnapshot(team=0, x=5.0, y=5.0, hp=200.0, max_hp=200.0)) == ("Ally Swarm", "swarm")
    assert _live_unit_meta(UnitSnapshot(team=1, x=5.0, y=5.0, hp=200.0, max_hp=200.0)) == ("Enemy Swarm", "swarm")
    assert _live_unit_meta(UnitSnapshot(team=0, x=5.0, y=5.0, hp=1000.0, max_hp=1000.0)) == ("Ally", "troop")
    assert _live_unit_meta(UnitSnapshot(team=1, x=5.0, y=5.0, hp=1000.0, max_hp=1000.0)) == ("Enemy", "troop")


def test_get_template_dir() -> None:
    """Verify state.py typed app.state accessors return configured directories."""
    from src.dashboard.state import get_ckpt_dir, get_logs_dir, get_static_dir

    mock_req = MagicMock()
    mock_req.app.state.template_dir = Path("data/card_templates")
    mock_req.app.state.ckpt_dir = Path("checkpoints")
    mock_req.app.state.static_dir = Path("src/dashboard/static")
    mock_req.app.state.logs_dir = Path("logs")
    assert get_template_dir(mock_req) == Path("data/card_templates")
    assert get_ckpt_dir(mock_req) == Path("checkpoints")
    assert get_static_dir(mock_req) == Path("src/dashboard/static")
    assert get_logs_dir(mock_req) == Path("logs")


def test_charts_allowlist_and_disabled_surfaces(client: TestClient) -> None:
    """Verify allow-listed chart route and disabled /logs + /docs endpoints."""
    res_bad = client.get("/api/charts/not_allowed")
    assert res_bad.status_code == 404
    res_logs = client.get("/logs/training_metrics.csv")
    assert res_logs.status_code == 404
    res_docs = client.get("/docs")
    assert res_docs.status_code == 404
    res_chart = client.get("/api/charts/training_curves")
    assert res_chart.status_code in (200, 404)


def test_baseline_eval_invalid_json_and_unhandled_500(tmp_path: Path) -> None:
    """Verify _read_baseline_eval handles corrupt JSON and global exception handler returns 500."""
    from fastapi import Request

    from src.dashboard import app as app_mod
    from src.dashboard import routes

    bad_json = tmp_path / "baseline_eval.json"
    bad_json.write_text("{corrupt", encoding="utf-8")
    assert routes._load_baselines(bad_json) == []
    assert routes._load_baselines(tmp_path / "missing.json") == []

    import asyncio

    scope = {"type": "http", "method": "GET", "path": "/boom", "headers": []}
    handler = app_mod.app.exception_handlers[Exception]
    resp = asyncio.run(handler(Request(scope), RuntimeError("boom")))  # type: ignore[arg-type]
    assert resp.status_code == 500


def test_checkpoint_sha256_mismatch_and_csrf_reset(tmp_path: Path) -> None:
    """Verify verify_checkpoint_sha256 rejects tampered files and reset_csrf_token rotates."""
    from src.dashboard import security
    from src.dashboard.model_loader import verify_checkpoint_sha256

    ckpt = tmp_path / "ppo_best.pt"
    ckpt.write_bytes(b"tampered")
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("aabbcc1122334455aabbcc1122334455aabbcc1122334455aabbcc1122334455  ppo_best.pt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_checkpoint_sha256(ckpt)

    old_tok = security.get_csrf_token()
    new_tok = security.reset_csrf_token()
    assert new_tok != old_tok
    assert len(new_tok) >= 32
    security._csrf_state["token"] = old_tok
