"""FastAPI application factory for the Clash Royale War Room dashboard."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles

from src.dashboard.routes import router as api_router
from src.dashboard.security import add_security_headers
from src.dashboard.state import DeckStore
from src.dashboard.streaming import router as ws_router

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
LOGS_DIR = ROOT_DIR / "logs"
CKPT_DIR = ROOT_DIR / "checkpoints"
TEMPLATE_DIR = ROOT_DIR / "data" / "card_templates"


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure writable dashboard directories exist when the server starts."""
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI dashboard application."""
    application = FastAPI(title="Clash Royale From-Scratch AI Dashboard", lifespan=_lifespan)
    application.state.deck_store = DeckStore()
    application.state.static_dir = STATIC_DIR
    application.state.logs_dir = LOGS_DIR
    application.state.ckpt_dir = CKPT_DIR
    application.state.template_dir = TEMPLATE_DIR

    application.add_middleware(GZipMiddleware, minimum_size=500)
    application.middleware("http")(add_security_headers)
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")
    application.mount("/logs", StaticFiles(directory=str(LOGS_DIR), check_dir=False), name="logs")
    application.include_router(api_router)
    application.include_router(ws_router)
    return application


app = create_app()
