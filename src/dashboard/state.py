"""Thread-safe application state container and typed app.state accessors."""

from __future__ import annotations

import threading
from pathlib import Path

from fastapi import Request, WebSocket

from src.env.cards import PLAYER_DEFAULT_DECK


class DeckStore:
    """Thread-safe active 8-card deck store replacing module-level globals."""

    def __init__(self, initial_deck: list[str] | None = None) -> None:
        """Initialize store with starter 8-card deck."""
        self._lock = threading.Lock()
        self._deck = list(initial_deck or PLAYER_DEFAULT_DECK)

    def get_deck(self) -> list[str]:
        """Return a snapshot copy of the active 8-card deck."""
        with self._lock:
            return list(self._deck)

    def set_deck(self, deck: list[str]) -> list[str]:
        """Replace the active 8-card deck and return the stored copy."""
        with self._lock:
            self._deck = list(deck)
            return list(self._deck)


def get_deck_store(request: Request) -> DeckStore:
    """FastAPI dependency returning the app's DeckStore."""
    store: DeckStore = request.app.state.deck_store
    return store


def get_ws_deck_store(ws: WebSocket) -> DeckStore:
    """Return DeckStore attached to the WebSocket application."""
    store: DeckStore = ws.app.state.deck_store
    return store


def get_template_dir(conn: Request | WebSocket) -> Path:
    """Return configured card template directory from app.state."""
    path: Path = conn.app.state.template_dir
    return path


def get_ckpt_dir(conn: Request | WebSocket) -> Path:
    """Return configured checkpoint directory from app.state."""
    path: Path = conn.app.state.ckpt_dir
    return path


def get_static_dir(conn: Request | WebSocket) -> Path:
    """Return configured static assets directory from app.state."""
    path: Path = conn.app.state.static_dir
    return path


def get_logs_dir(conn: Request | WebSocket) -> Path:
    """Return configured logs directory from app.state."""
    path: Path = conn.app.state.logs_dir
    return path
