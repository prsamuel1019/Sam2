"""Shared pytest fixtures for simulator, model, and dashboard tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from src.dashboard.app import app
from src.env.cards import PLAYER_DEFAULT_DECK
from src.env.cr_sim import ClashRoyaleSimEnv
from src.model.policy_net import ClashPolicyNet


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Return a FastAPI TestClient bound to the dashboard app, with lifespan."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def reset_deck() -> Iterator[None]:
    """Restore the default 8-card deck before and after every test."""
    app.state.deck_store.set_deck(PLAYER_DEFAULT_DECK)
    yield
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
