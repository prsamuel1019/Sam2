"""Static asset caching, CSP hygiene, and accessibility landmark smoke tests."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient


def test_static_assets_and_cache_control(client: TestClient) -> None:
    """Verify /static/styles.css and /static/app.js return 200 with Cache-Control header."""
    res_css = client.get("/static/styles.css")
    res_js = client.get("/static/app.js")
    assert res_css.status_code == 200
    assert res_js.status_code == 200
    assert res_css.headers.get("cache-control") == "public, max-age=3600"


def test_index_has_no_inline_code_and_valid_aria_tabs() -> None:
    """Verify index.html has zero inline scripts/styles/handlers and paired tab/tabpanel ARIA."""
    html = (Path(__file__).resolve().parents[1] / "src" / "dashboard" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "<style" not in html.lower()
    assert not re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", html, flags=re.IGNORECASE)
    assert not re.search(r"\son[a-z]+\s*=", html, flags=re.IGNORECASE)
    tab_controls = re.findall(r'role="tab"[^>]*aria-controls="([^"]+)"', html)
    panel_ids = re.findall(r'id="([^"]+)"[^>]*role="tabpanel"', html)
    assert len(tab_controls) == 2 and set(tab_controls) == set(panel_ids)
    assert 'role="progressbar"' in html and "skip-link" in html
