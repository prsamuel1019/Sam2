"""Playwright end-to-end keyboard navigation and live DOM smoke test."""

from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn

from src.dashboard.app import app


def _free_port() -> int:
    """Bind an ephemeral localhost port and return its number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.e2e
def test_dashboard_e2e_keyboard_and_tabs() -> None:
    """Verify dashboard loads cleanly, supports manual tab activation, and Alt+H/Alt+P shortcuts."""
    pw = pytest.importorskip("playwright.sync_api")
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(40):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)

        with pw.sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(f"http://127.0.0.1:{port}/", wait_until="domcontentloaded")

            assert page.locator("#tabSim").get_attribute("aria-selected") == "true"
            page.locator("#tabReal").focus()
            page.keyboard.press("Enter")
            assert page.locator("#tabReal").get_attribute("aria-selected") == "true"
            assert page.locator("#panelReal").is_visible()

            page.keyboard.press("Alt+h")
            assert page.locator("#heatmapBtn").get_attribute("aria-pressed") == "false"
            page.keyboard.press("Alt+p")
            assert page.locator("#pauseBtn").get_attribute("aria-pressed") == "true"
            assert errors == []
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=2.0)
