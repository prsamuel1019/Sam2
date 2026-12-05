"""Playwright end-to-end keyboard navigation, axe-core WCAG 2.1 AA, and live DOM test."""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

import pytest
import uvicorn

from src.dashboard.app import app

WCAG_TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]


def _free_port() -> int:
    """Bind an ephemeral localhost port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_port(port: int) -> None:
    """Wait briefly until the local uvicorn socket starts accepting connections."""
    for _ in range(40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)


def _assert_wcag_clean(axe: Any, page: Any, mode_label: str) -> None:
    """Run axe-core WCAG 2.1 AA audit and assert zero violations."""
    res = axe.run(page, options={"runOnly": WCAG_TAGS})
    violations = res.response.get("violations", [])
    assert violations == [], f"WCAG 2.1 AA violations in {mode_label}: {violations}"


def _verify_keyboard_and_a11y(axe: Any, page: Any) -> None:
    """Exercise tab activation, Alt shortcuts, and WCAG 2.1 AA checks across both modes."""
    _assert_wcag_clean(axe, page, "Sim mode")
    assert page.locator("#tabSim").get_attribute("aria-selected") == "true"
    page.locator("#tabReal").focus()
    page.keyboard.press("Enter")
    assert page.locator("#tabReal").get_attribute("aria-selected") == "true"
    assert page.locator("#panelReal").is_visible()
    _assert_wcag_clean(axe, page, "Real mode")
    page.keyboard.press("Alt+h")
    assert page.locator("#heatmapBtn").get_attribute("aria-pressed") == "false"
    page.keyboard.press("Alt+p")
    assert page.locator("#pauseBtn").get_attribute("aria-pressed") == "true"


@pytest.mark.e2e
def test_dashboard_e2e_keyboard_and_tabs() -> None:
    """Verify dashboard loads cleanly, passes axe-core WCAG 2.1 AA, and handles keyboard nav."""
    pw = pytest.importorskip("playwright.sync_api")
    axe_mod = pytest.importorskip("axe_playwright_python.sync_playwright")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        _wait_port(port)
        with pw.sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")
            _verify_keyboard_and_a11y(axe_mod.Axe(), page)
            assert errors == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=2.0)
