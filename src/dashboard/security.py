"""HTTP security headers, POST payload size guard, and WebSocket origin validation."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from urllib.parse import urlparse

from fastapi import Request, Response
from fastapi.responses import JSONResponse

MAX_POST_BODY_BYTES: int = 8192
STATIC_CACHE_CONTROL: str = "public, max-age=3600"
CSP_POLICY: str = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)


def is_allowed_ws_origin(origin: str | None) -> bool:
    """Allow same-machine loopback origins (or empty Origin for local clients) on WebSocket."""
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost", "::1")


async def _validate_post_body_size(request: Request) -> JSONResponse | None:
    """Reject POST requests missing Content-Length or exceeding MAX_POST_BODY_BYTES."""
    if request.method != "POST":
        return None
    raw_len = request.headers.get("content-length")
    if raw_len is None or not raw_len.isdigit():
        return JSONResponse({"ok": False, "error": "Content-Length header required."}, status_code=411)
    if int(raw_len) > MAX_POST_BODY_BYTES or len(await request.body()) > MAX_POST_BODY_BYTES:
        return JSONResponse({"ok": False, "error": "Payload too large."}, status_code=413)
    return None


async def add_security_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attach hardened HTTP security headers and enforce POST payload size bounds."""
    rejected = await _validate_post_body_size(request)
    if rejected is not None:
        return rejected
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = STATIC_CACHE_CONTROL
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"
    response.headers["Content-Security-Policy"] = CSP_POLICY
    return response
