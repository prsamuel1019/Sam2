"""Static asset caching, CSP hygiene, and accessibility landmark smoke tests."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

JS_MODULES = ("main.js", "state.js", "a11y.js", "api.js", "canvas.js", "hud.js", "ws.js")


def test_static_assets_and_cache_control(client: TestClient) -> None:
    """Verify /static/styles.css and modular ES scripts return 200 with Cache-Control header."""
    res_css = client.get("/static/styles.css")
    assert res_css.status_code == 200
    assert res_css.headers.get("cache-control") == "public, max-age=3600"
    for mod in JS_MODULES:
        res_js = client.get(f"/static/{mod}")
        assert res_js.status_code == 200, f"Missing static module: {mod}"
        assert res_js.headers.get("cache-control") == "public, max-age=3600"


def test_index_has_no_inline_code_and_valid_aria_tabs() -> None:
    """Verify index.html has zero inline scripts/styles/handlers and WCAG/ARIA landmarks."""
    html = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "<style" not in html.lower()
    assert not re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", html, flags=re.IGNORECASE)
    assert not re.search(r"\son[a-z]+\s*=", html, flags=re.IGNORECASE)
    tab_controls = re.findall(r'role="tab"[^>]*aria-controls="([^"]+)"', html)
    panel_ids = re.findall(r'id="([^"]+)"[^>]*role="tabpanel"', html)
    assert len(tab_controls) == 2
    assert set(tab_controls) == set(panel_ids)
    assert 'role="progressbar"' in html
    assert "aria-valuetext=" in html
    assert "skip-link" in html
    assert "<noscript>" in html
    assert 'name="color-scheme"' in html
    assert 'id="arenaSummary"' in html
    assert 'id="heatmapTableBody"' in html
    assert 'aria-labelledby="arenaHeading"' in html
    assert 'aria-describedby="arenaSummary"' in html
    assert 'id="statusMsg"' in html
    assert '<div class="tabs" role="tablist"' in html
    assert 'role="log"' not in html
