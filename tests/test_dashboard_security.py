"""Tests for dashboard HTTP security headers, CSP, WebSocket origin checks, and POST limits."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


@pytest.mark.parametrize("route", ["/", "/api/cards"])
def test_security_headers_and_strict_csp(client: TestClient, route: str) -> None:
    """Verify strict CSP (no unsafe-inline) and isolation headers on HTML and JSON routes."""
    res = client.get(route)
    assert res.status_code == 200
    csp = res.headers.get("content-security-policy", "")
    assert "unsafe-inline" not in csp and "connect-src 'self'" in csp
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("cross-origin-opener-policy") == "same-origin"
    assert res.headers.get("cross-origin-resource-policy") == "same-origin"


@pytest.mark.parametrize("origin", ["https://evil.example", "http://10.0.0.5:8000", "ftp://localhost"])
def test_ws_rejects_disallowed_origin(client: TestClient, origin: str) -> None:
    """Verify /ws/battle rejects non-loopback or non-HTTP(S) WebSocket origins."""
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws/battle?mode=sim", headers={"origin": origin}),
    ):
        pass


def test_post_requires_content_length_and_size_limit(client: TestClient) -> None:
    """Verify POST requests without Content-Length get 411 and >8192-byte bodies get 413."""
    res_no_len = client.post("/api/deck", content=iter([b'{"deck": []}']), headers={"Content-Type": "application/json"})
    assert res_no_len.status_code == 411
    big_body = b'{"deck": ["' + b"A" * 9000 + b'"]}'
    res_big = client.post("/api/deck", content=big_body, headers={"Content-Type": "application/json"})
    assert res_big.status_code == 413
