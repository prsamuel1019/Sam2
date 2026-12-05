"""HTTP API routes for the Clash Royale War Room dashboard."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import torch
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.dashboard.model_loader import load_best_model
from src.dashboard.schemas import CaptureTemplateRequest, DeckUpdateRequest
from src.dashboard.security import get_csrf_token
from src.dashboard.state import DeckStore, get_deck_store
from src.env.cards import CARD_DB, PLAYER_DEFAULT_DECK
from src.live.calibration import EmulatorCalibration, find_clash_window
from src.live.screen_capture import ScreenCapture
from src.live.vision_extractor import VisionStateExtractor
from src.spec import DECK_SIZE

logger = logging.getLogger(__name__)
router = APIRouter()
DeckStoreDep = Annotated[DeckStore, Depends(get_deck_store)]
ALLOWED_CHART_NAMES: frozenset[str] = frozenset({"training_curves", "baseline_comparison"})


def _load_baselines(eval_path: Path) -> list[dict[str, object]]:
    """Read baseline_eval.json safely, returning [] on missing or malformed JSON."""
    if not eval_path.exists():
        return []
    try:
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Unable to parse baseline eval JSON %s: %s", eval_path, exc)
        return []


@router.get("/")
def index(request: Request) -> HTMLResponse:
    """Serve the accessible Clash Royale War Room dashboard with per-process CSRF token."""
    static_dir: Path = request.app.state.static_dir
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    token = str(getattr(request.app.state, "csrf_token", get_csrf_token()))
    rendered = html.replace('name="csrf-token" content=""', f'name="csrf-token" content="{token}"')
    resp = HTMLResponse(content=rendered)
    resp.set_cookie(key="csrf_token", value=token, httponly=False, samesite="strict", path="/")
    return resp


@router.get("/api/charts/{name}")
def get_chart(name: str, request: Request) -> FileResponse:
    """Serve allow-listed training and benchmark PNG charts from logs_dir."""
    if name not in ALLOWED_CHART_NAMES:
        raise HTTPException(status_code=404, detail="Chart not found")
    logs_dir: Path = request.app.state.logs_dir
    chart_path = logs_dir / f"{name}.png"
    if not chart_path.exists():
        raise HTTPException(status_code=404, detail="Chart not generated yet")
    return FileResponse(chart_path, media_type="image/png")


@router.get("/api/status")
def status(request: Request, store: DeckStoreDep) -> JSONResponse:
    """Return active checkpoint, parameter count, device info, and benchmark summaries."""
    ckpt_dir: Path = request.app.state.ckpt_dir
    logs_dir: Path = request.app.state.logs_dir
    model, ckpt_name = load_best_model(ckpt_dir)
    baselines = _load_baselines(logs_dir / "baseline_eval.json")
    win_info = find_clash_window()
    return JSONResponse(
        {
            "checkpoint": ckpt_name,
            "param_count": model.count_parameters(),
            "device": "gpu" if torch.cuda.is_available() else "cpu",
            "has_training_curves": (logs_dir / "training_curves.png").exists(),
            "has_baseline_chart": (logs_dir / "baseline_comparison.png").exists(),
            "baselines": baselines,
            "active_deck": store.get_deck(),
            "window_detected": win_info is not None,
        }
    )


@router.get("/api/cards")
def list_cards(store: DeckStoreDep) -> JSONResponse:
    """Return all 110 enriched Clash Royale cards and the active/default 8-card deck."""
    cards = sorted(
        [
            {"name": c["name"], "elixir": int(c["elixir"]), "role": c["role"], "card_type": c["card_type"]}
            for c in CARD_DB.values()
        ],
        key=lambda x: (int(x["elixir"]), str(x["name"])),
    )
    return JSONResponse(
        {"count": len(cards), "cards": cards, "default_deck": PLAYER_DEFAULT_DECK, "active_deck": store.get_deck()}
    )


@router.post("/api/deck")
def update_deck(req: DeckUpdateRequest, store: DeckStoreDep) -> JSONResponse:
    """Update the active 8-card deck used by the live vision tracker and simulator."""
    valid = [c for c in req.deck if c in CARD_DB]
    if len(valid) != DECK_SIZE:
        return JSONResponse({"ok": False, "error": "Please select exactly 8 valid cards."}, status_code=400)
    return JSONResponse({"ok": True, "active_deck": store.set_deck(valid)})


@router.post("/api/capture_template")
def capture_template(
    req: CaptureTemplateRequest,
    request: Request,
    store: DeckStoreDep,
) -> JSONResponse:
    """Capture a card slot crop from the open Clash Royale window so CV recognizes that card anytime."""
    if req.card_name not in CARD_DB:
        return JSONResponse({"ok": False, "error": "Unknown card name."}, status_code=400)
    calib = EmulatorCalibration.load()
    cap = ScreenCapture(calib, auto_detect_window=True)
    template_dir: Path = request.app.state.template_dir
    try:
        frame = cap.grab_bgr(crop_playfield=True)
        extractor = VisionStateExtractor(calib, template_dir=template_dir, deck=store.get_deck())
        out_path = extractor.save_slot_template(frame, req.slot, req.card_name)
        return JSONResponse({"ok": True, "card_name": req.card_name, "saved": out_path.name})
    except ValueError as exc:
        logger.warning("Template capture validation error: %s", exc)
        return JSONResponse({"ok": False, "error": "Unable to capture template from game window."}, status_code=400)
    finally:
        cap.close()
