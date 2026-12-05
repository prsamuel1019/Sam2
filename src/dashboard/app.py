"""FastAPI application factory for the Clash Royale War Room dashboard."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import CKPT_DIR, LOGS_DIR, STATIC_DIR, TEMPLATE_DIR, Settings
from src.dashboard.routes import router as api_router
from src.dashboard.security import RateLimiter, add_security_headers, get_csrf_token
from src.dashboard.state import DeckStore
from src.dashboard.streaming import MAX_WS_CLIENTS
from src.dashboard.streaming import router as ws_router

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)


def _allowed_hosts() -> list[str]:
    """Return allowed Host headers from DASHBOARD_ALLOWED_HOSTS or safe loopback defaults."""
    return list(Settings.from_env().allowed_hosts)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure writable dashboard directories exist when the server starts."""
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    yield


def create_app() -> FastAPI:
    """Construct and configure the hardened FastAPI dashboard application."""
    debug_docs = Settings.from_env().dashboard_debug
    application = FastAPI(
        title="Clash Royale From-Scratch AI Dashboard",
        lifespan=_lifespan,
        docs_url="/docs" if debug_docs else None,
        redoc_url="/redoc" if debug_docs else None,
        openapi_url="/openapi.json" if debug_docs else None,
    )
    application.state.deck_store = DeckStore()
    application.state.rate_limiter = RateLimiter()
    application.state.ws_semaphore = asyncio.Semaphore(MAX_WS_CLIENTS)
    application.state.static_dir = STATIC_DIR
    application.state.logs_dir = LOGS_DIR
    application.state.ckpt_dir = CKPT_DIR
    application.state.template_dir = TEMPLATE_DIR
    application.state.csrf_token = get_csrf_token()

    @application.exception_handler(Exception)
    async def _unhandled_exception(_request: Request, exc: Exception) -> JSONResponse:
        """Return generic 500 response with request_id without leaking tracebacks."""
        req_id = uuid.uuid4().hex[:12]
        logger.error("Unhandled error request_id=%s: %s", req_id, exc)
        return JSONResponse({"ok": False, "error": "Internal error", "request_id": req_id}, status_code=500)

    application.add_middleware(TrustedHostMiddleware, allowed_hosts=_allowed_hosts())
    application.add_middleware(GZipMiddleware, minimum_size=500)
    application.middleware("http")(add_security_headers)
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")
    application.include_router(api_router)
    application.include_router(ws_router)
    return application


app = create_app()
