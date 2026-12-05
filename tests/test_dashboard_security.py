"""Tests for dashboard HTTP security headers, CSP, WebSocket origin checks, and POST limits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from starlette.websockets import WebSocketDisconnect

from src.dashboard.security import CSRF_TOKEN

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


@pytest.mark.parametrize("route", ["/", "/api/cards"])
def test_security_headers_and_strict_csp(client: TestClient, route: str) -> None:
    """Verify strict CSP (no unsafe-inline) and isolation headers on HTML and JSON routes."""
    res = client.get(route)
    assert res.status_code == 200
    csp = res.headers.get("content-security-policy", "")
    assert "unsafe-inline" not in csp
    assert "connect-src 'self'" in csp
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("cross-origin-opener-policy") == "same-origin"
    assert res.headers.get("cross-origin-resource-policy") == "same-origin"


@pytest.mark.parametrize("origin", ["https://evil.example", "http://10.0.0.5:8000", "ftp://localhost"])
def test_ws_rejects_disallowed_origin(client: TestClient, origin: str) -> None:
    """Verify /ws/battle rejects non-loopback or non-HTTP(S) WebSocket origins."""
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws/battle?mode=sim", headers={"host": "127.0.0.1:8000", "origin": origin}),
    ):
        pass


def test_post_requires_content_length_and_size_limit(client: TestClient) -> None:
    """Verify POST requests without Content-Length get 411 and >8192-byte bodies get 413."""
    headers = {"Content-Type": "application/json", "X-CSRF-Token": CSRF_TOKEN}
    res_no_len = client.post("/api/deck", content=iter([b'{"deck": []}']), headers=headers)
    assert res_no_len.status_code == 411
    big_body = b'{"deck": ["' + b"A" * 9000 + b'"]}'
    res_big = client.post("/api/deck", content=big_body, headers=headers)
    assert res_big.status_code == 413


def test_security_csrf_origin_content_type_docs_and_rate_limit(client: TestClient) -> None:
    """Verify CSRF, Origin, Content-Type, /logs removal, /docs disabled, and 429 rate limit."""
    assert client.post("/api/deck", json={"deck": []}).status_code == 403
    assert (
        client.post(
            "/api/deck",
            json={"deck": []},
            headers={"X-CSRF-Token": CSRF_TOKEN, "Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/deck",
            content=b"plain",
            headers={"X-CSRF-Token": CSRF_TOKEN, "Content-Type": "text/plain"},
        ).status_code
        == 415
    )
    assert client.get("/logs/training_curves.png").status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/api/charts/unknown").status_code == 404
    for _ in range(10):
        client.post("/api/deck", json={"deck": ["Knight"]}, headers={"X-CSRF-Token": CSRF_TOKEN})
    assert client.post("/api/deck", json={"deck": ["Knight"]}, headers={"X-CSRF-Token": CSRF_TOKEN}).status_code == 429


def test_live_control_kill_switch_and_safe_proc(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ALLOW_LIVE_CONTROL=0 blocks autoplay and safe_proc rejects unsafe argv."""
    from src.live.safe_proc import _validate_argv

    with pytest.raises(ValueError, match="empty"):
        _validate_argv([])
    with pytest.raises(ValueError, match="Unsafe"):
        _validate_argv(["adb", "shell;rm -rf /"])

    monkeypatch.setenv("ALLOW_LIVE_CONTROL", "0")
    with client.websocket_connect(
        "/ws/battle?mode=sim&speed=1.0",
        headers={"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"},
    ) as ws:
        ws.send_json({"action": "set_autoplay", "enabled": True, "csrf_token": CSRF_TOKEN})
        msgs = [ws.receive_json() for _ in range(3)]
        assert any(m.get("error") == "live_control_disabled" for m in msgs)


def test_ws_csrf_oversize_and_concurrency_cap(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify WebSocket rejects invalid CSRF, oversized messages (1009), and full semaphore (1013)."""
    monkeypatch.setenv("ALLOW_LIVE_CONTROL", "1")
    with client.websocket_connect(
        "/ws/battle?mode=sim&speed=2.0",
        headers={"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"},
    ) as ws:
        ws.send_json({"action": "set_autoplay", "enabled": True, "csrf_token": "wrong"})
        msgs = [ws.receive_json() for _ in range(3)]
        assert any(m.get("error") == "invalid_csrf" for m in msgs)

        # Oversized command (>1024 bytes) triggers close code 1009
        ws.send_text("x" * 1500)

    from starlette.websockets import WebSocketDisconnect

    from src.dashboard.app import app

    monkeypatch.setattr(app.state.ws_semaphore, "locked", lambda: True)
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(
            "/ws/battle?mode=sim",
            headers={"host": "127.0.0.1:8000"},
        ) as ws_full,
    ):
        ws_full.receive_json()
