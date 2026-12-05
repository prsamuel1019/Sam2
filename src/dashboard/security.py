"""HTTP security headers, CSRF, origin/host validation, rate limits, and body caps."""

from __future__ import annotations

import secrets
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from urllib.parse import urlparse

from fastapi import Request, Response
from fastapi.responses import JSONResponse

MAX_POST_BODY_BYTES: int = 8192
STATIC_CACHE_CONTROL: str = "public, max-age=3600"
RATE_LIMIT_MAX_REQS: int = 10
RATE_LIMIT_WINDOW_SEC: float = 60.0
MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
RATE_LIMITED_PATHS: frozenset[str] = frozenset({"/api/deck", "/api/capture_template"})
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_csrf_state: dict[str, str] = {"token": secrets.token_urlsafe(32)}
CSRF_TOKEN: str = _csrf_state["token"]  # module-level alias for backward compat
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def get_csrf_token() -> str:
    """Return the active per-process CSRF token."""
    return _csrf_state["token"]


def reset_csrf_token() -> str:
    """Regenerate the per-process CSRF token (test isolation / rotation)."""
    _csrf_state["token"] = secrets.token_urlsafe(32)
    return _csrf_state["token"]


CSP_POLICY: str = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; font-src 'self'; frame-src 'none'; worker-src 'none'; "
    "manifest-src 'none'; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'self'"
)


def is_loopback_origin(origin: str | None) -> bool:
    """Return True if origin is a valid http/https loopback origin."""
    if not origin:
        return False
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in LOOPBACK_HOSTS


def is_allowed_ws_origin(origin: str | None, require_origin: bool = False) -> bool:
    """Validate WebSocket Origin header; reject empty Origin when live control is requested."""
    if not origin:
        return not require_origin
    return is_loopback_origin(origin)


def reset_rate_limits() -> None:
    """Clear per-IP rate limit buckets (used by test fixtures)."""
    _RATE_BUCKETS.clear()


def _check_rate_limit(request: Request) -> JSONResponse | None:
    """Enforce per-IP sliding window limit on sensitive mutating endpoints."""
    if request.url.path not in RATE_LIMITED_PATHS:
        return None
    client_ip = request.client.host if request.client else "127.0.0.1"
    key = f"{client_ip}:{request.url.path}"
    now = time.monotonic()
    bucket = _RATE_BUCKETS[key]
    while bucket and now - bucket[0] > RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX_REQS:
        return JSONResponse({"ok": False, "error": "Rate limit exceeded."}, status_code=429)
    bucket.append(now)
    return None


def _validate_mutating_headers(request: Request) -> JSONResponse | None:
    """Validate Origin, Sec-Fetch-Site, Content-Type, and X-CSRF-Token on mutating calls."""
    origin = request.headers.get("origin")
    if origin is not None and not is_loopback_origin(origin):
        return JSONResponse({"ok": False, "error": "Forbidden cross-origin request."}, status_code=403)
    sec_fetch = request.headers.get("sec-fetch-site")
    if sec_fetch is not None and sec_fetch not in ("same-origin", "none"):
        return JSONResponse({"ok": False, "error": "Forbidden cross-site fetch."}, status_code=403)
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("application/json"):
        return JSONResponse({"ok": False, "error": "Content-Type must be application/json."}, status_code=415)
    token = request.headers.get("x-csrf-token", "")
    if not token or not secrets.compare_digest(token, get_csrf_token()):
        return JSONResponse({"ok": False, "error": "Invalid or missing CSRF token."}, status_code=403)
    return None


async def _validate_body_size(request: Request) -> JSONResponse | None:
    """Enforce Content-Length presence and streaming body cap <= MAX_POST_BODY_BYTES."""
    raw_len = request.headers.get("content-length")
    if raw_len is None or not raw_len.isdigit():
        return JSONResponse({"ok": False, "error": "Content-Length header required."}, status_code=411)
    if int(raw_len) > MAX_POST_BODY_BYTES:
        return JSONResponse({"ok": False, "error": "Payload too large."}, status_code=413)
    total = 0
    chunks: list[bytes] = []
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_POST_BODY_BYTES:
            return JSONResponse({"ok": False, "error": "Payload too large."}, status_code=413)
        chunks.append(chunk)
    request._body = b"".join(chunks)
    return None


async def add_security_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Enforce CSRF/Origin/rate/body guards on mutations and attach security headers."""
    if request.method in MUTATING_METHODS:
        err = _validate_mutating_headers(request) or _check_rate_limit(request) or await _validate_body_size(request)
        if err is not None:
            return err
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = STATIC_CACHE_CONTROL
    elif request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"
    response.headers["Content-Security-Policy"] = CSP_POLICY
    return response
