"""Shared pytest fixtures for simulator, model, and dashboard tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient

from src.dashboard.app import app
from src.dashboard.security import reset_rate_limits
from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.sim import ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Return a FastAPI TestClient bound to loopback with lifespan."""
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        yield c


@pytest.fixture(autouse=True)
def reset_deck() -> Iterator[None]:
    """Restore the default 8-card deck and rate limits before and after every test."""
    reset_rate_limits()
    app.state.rate_limiter.clear()
    app.state.deck_store.set_deck(PLAYER_DEFAULT_DECK)
    yield
    reset_rate_limits()
    app.state.rate_limiter.clear()
    app.state.deck_store.set_deck(PLAYER_DEFAULT_DECK)


@pytest.fixture
def blank_model() -> ClashPolicyNet:
    """Return a freshly initialized ClashPolicyNet in eval mode."""
    return ClashPolicyNet().eval()


@pytest.fixture
def sim_env() -> ClashRoyaleSimEnv:
    """Return a seeded no-op ClashRoyaleSimEnv for deterministic unit tests."""
    env = ClashRoyaleSimEnv(opponent_mode="noop", seed=42)
    env.reset(seed=42)
    return env
