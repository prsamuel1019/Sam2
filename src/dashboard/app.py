"""FastAPI + WebSocket Live Tactical Arena, 110-Card Deck & Heatmap Dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

import torch
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.env.cards import CARD_DB, PLAYER_DEFAULT_DECK, get_card
from src.env.cr_sim import OPPONENT_MODES, ClashRoyaleSimEnv
from src.env.state_encoder import ARENA_W
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration, find_clash_window
from src.live.screen_capture import ScreenCapture
from src.live.vision_extractor import VisionStateExtractor
from src.model.policy_net import ClashPolicyNet

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
LOGS_DIR = ROOT_DIR / "logs"
CKPT_DIR = ROOT_DIR / "checkpoints"
TEMPLATE_DIR = ROOT_DIR / "data" / "card_templates"

logger = logging.getLogger(__name__)

app = FastAPI(title="Clash Royale From-Scratch AI Dashboard")
app.add_middleware(GZipMiddleware, minimum_size=500)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/logs", StaticFiles(directory=str(LOGS_DIR)), name="logs")

ACTIVE_DECK: list[str] = list(PLAYER_DEFAULT_DECK)
_ALLOWED_WS_MODES = frozenset({"sim", "real", "bluestacks"})


def _is_allowed_ws_origin(origin: str | None) -> bool:
    """Allow same-machine loopback origins (or empty Origin for local clients) on WebSocket."""
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in ("127.0.0.1", "localhost", "::1")


@app.middleware("http")
async def add_security_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attach hardened HTTP security headers and enforce POST payload size bounds."""
    if request.method == "POST":
        raw_len = request.headers.get("content-length")
        if raw_len is None or not raw_len.isdigit():
            return JSONResponse({"ok": False, "error": "Content-Length header required."}, status_code=411)
        if int(raw_len) > 8192 or len(await request.body()) > 8192:
            return JSONResponse({"ok": False, "error": "Payload too large."}, status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "public, max-age=3600"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), geolocation=(), microphone=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; "
        "frame-ancestors 'none'; form-action 'self'"
    )
    return response


class DeckUpdateRequest(BaseModel):
    deck: list[Annotated[str, Field(min_length=1, max_length=40)]] = Field(min_length=8, max_length=8)


class CaptureTemplateRequest(BaseModel):
    slot: int = Field(ge=0, le=3)
    card_name: str = Field(min_length=1, max_length=40)


def _load_best_model() -> tuple[ClashPolicyNet, str]:
    """Load the highest-priority saved policy checkpoint or initialize a blank model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClashPolicyNet().to(device)
    for fname in ["ppo_best.pt", "ppo_latest.pt", "bc_best.pt"]:
        p = CKPT_DIR / fname
        if p.exists():
            ckpt = torch.load(p, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            return model, fname
    model.eval()
    return model, "untrained_blank"


def _hand_metadata(hand: list[str]) -> list[dict[str, Any]]:
    """Build card cost, role, and flying metadata dictionaries for each card in hand."""
    items: list[dict[str, Any]] = []
    for name in hand:
        try:
            c = get_card(name)
            items.append(
                {
                    "name": name,
                    "elixir": int(c["elixir"]),
                    "role": c["role"],
                    "card_type": c["card_type"],
                    "is_flying": bool(c["is_flying"]),
                }
            )
        except KeyError:
            items.append({"name": name, "elixir": 3, "role": "troop", "card_type": "troop", "is_flying": False})
    return items


def _infer_step(
    model: ClashPolicyNet,
    device: torch.device,
    obs: dict[str, Any],
) -> tuple[int, int, int, float, dict[str, Any]]:
    """Run one forward inference step and return (card_act, tx, ty, latency_ms, raw_out)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        g = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
        s = torch.from_numpy(obs["scalars"]).unsqueeze(0).to(device)
        cm = torch.from_numpy(obs["card_mask"]).unsqueeze(0).bool().to(device)
        tm = torch.from_numpy(obs["tile_mask"]).unsqueeze(0).bool().to(device)
        out = model.predict_with_heatmap(g, s, cm, tm, deterministic=False)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    c_act = int(out["card_action"][0])
    t_act = int(out["tile_action"][0])
    return c_act, t_act % ARENA_W, t_act // ARENA_W, latency_ms, out


@app.get("/")
def index() -> FileResponse:
    """Serve the accessible Clash Royale War Room dashboard."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> JSONResponse:
    """Return active checkpoint, parameter count, device info, and benchmark summaries."""
    model, ckpt_name = _load_best_model()
    eval_path = LOGS_DIR / "baseline_eval.json"
    baselines = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []
    win_info = find_clash_window()
    return JSONResponse(
        {
            "checkpoint": ckpt_name,
            "param_count": model.count_parameters(),
            "param_budget": 10_000_000,
            "device": f"cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "cpu",
            "baselines": baselines,
            "has_training_curves": (LOGS_DIR / "training_curves.png").exists(),
            "has_baseline_chart": (LOGS_DIR / "baseline_comparison.png").exists(),
            "active_deck": ACTIVE_DECK,
            "detected_window": win_info["title"] if win_info else None,
        }
    )


@app.get("/api/cards")
def list_cards() -> JSONResponse:
    """Return all 110 enriched Clash Royale cards and the active/default 8-card deck."""
    cards = sorted(
        [
            {"name": c["name"], "elixir": int(c["elixir"]), "role": c["role"], "card_type": c["card_type"]}
            for c in CARD_DB.values()
        ],
        key=lambda x: (x["elixir"], x["name"]),
    )
    return JSONResponse(
        {"count": len(cards), "cards": cards, "default_deck": PLAYER_DEFAULT_DECK, "active_deck": ACTIVE_DECK}
    )


@app.post("/api/deck")
def update_deck(req: DeckUpdateRequest) -> JSONResponse:
    """Update the active 8-card deck used by the live vision tracker and simulator."""
    global ACTIVE_DECK
    valid = [c for c in req.deck if c in CARD_DB]
    if len(valid) != 8:
        return JSONResponse({"ok": False, "error": "Please select exactly 8 valid cards."}, status_code=400)
    ACTIVE_DECK = valid
    return JSONResponse({"ok": True, "active_deck": ACTIVE_DECK})


@app.post("/api/capture_template")
def capture_template(req: CaptureTemplateRequest) -> JSONResponse:
    """Capture a card slot crop from the open Clash Royale window so CV recognizes that card anytime."""
    if req.card_name not in CARD_DB:
        return JSONResponse({"ok": False, "error": "Unknown card name."}, status_code=400)
    calib = EmulatorCalibration.load()
    cap = ScreenCapture(calib, auto_detect_window=True)
    try:
        frame = cap.grab_bgr(crop_playfield=True)
        extractor = VisionStateExtractor(calib, template_dir=TEMPLATE_DIR, deck=ACTIVE_DECK)
        out_path = extractor.save_slot_template(frame, req.slot, req.card_name)
        return JSONResponse({"ok": True, "card_name": req.card_name, "saved": out_path.name})
    except ValueError as exc:
        logger.warning("Template capture validation error: %s", exc)
        return JSONResponse({"ok": False, "error": "Unable to capture template from game window."}, status_code=400)
    finally:
        cap.close()


async def _run_real_stream(
    ws: WebSocket,
    model: ClashPolicyNet,
    ckpt_name: str,
    device: torch.device,
    state: dict[str, Any],
) -> None:
    """Capture frames from the live game window, run inference, and stream HUD updates."""
    calib = EmulatorCalibration.load()
    cap = ScreenCapture(calib, auto_detect_window=True)
    extractor = VisionStateExtractor(calib, template_dir=TEMPLATE_DIR, deck=ACTIVE_DECK)
    ctrl = ADBController(calib, dry_run=not state["auto_play"], input_mode="win32")
    ctrl.connect()
    try:
        while True:
            ctrl.dry_run = not state["auto_play"]
            if extractor.deck != ACTIVE_DECK:
                extractor.set_deck(ACTIVE_DECK)

            frame = cap.grab_bgr(crop_playfield=True)
            obs = extractor.frame_to_observation(frame)
            c_act, tx, ty, latency_ms, out = _infer_step(model, device, obs)
            executed = False
            if c_act != 4:
                executed = ctrl.play_card(c_act, tx, ty)
                if executed and state["auto_play"]:
                    extractor.record_played_slot(c_act)

            hand = list(obs["hand"])
            win_title = cap.last_window_info["title"] if cap.last_window_info else "No Clash Royale window found"
            await ws.send_json(
                {
                    "mode": "real",
                    "window_title": win_title,
                    "window_found": cap.last_window_info is not None,
                    "auto_play": state["auto_play"],
                    "checkpoint": ckpt_name,
                    "param_count": model.count_parameters(),
                    "latency_ms": round(latency_ms, 2),
                    "elixir": round(float(obs["elixir"]), 2),
                    "match_time": 0.0,
                    "time_remaining": 180.0,
                    "is_double_elixir": False,
                    "opponent_policy": "Real Clash Royale",
                    "hand": hand,
                    "hand_meta": _hand_metadata(hand),
                    "ready": obs["ready"],
                    "next_card": extractor.cycle_queue[0] if extractor.cycle_queue else "",
                    "card_action": c_act,
                    "tile_x": tx,
                    "tile_y": ty,
                    "executed": executed,
                    "card_probs": [round(float(x), 3) for x in out["card_probs"][0].cpu().tolist()],
                    "heatmap": out["preview_heatmap"].cpu().numpy().round(4).tolist(),
                    "units": [
                        {
                            "team": u.team,
                            "name": "Ally" if u.team == 0 else "Enemy",
                            "role": "troop",
                            "is_flying": u.is_flying,
                            "x": round(u.x, 1),
                            "y": round(u.y, 1),
                            "hp": round(u.hp),
                            "max_hp": round(u.max_hp),
                        }
                        for u in obs["units"]
                    ],
                    "spells": [],
                    "towers": [
                        {
                            "team": t.team,
                            "kind": t.kind,
                            "x": t.x,
                            "y": t.y,
                            "hp": round(t.hp),
                            "max_hp": round(t.max_hp),
                        }
                        for t in obs["towers"]
                    ],
                    "crowns": [0, 0],
                    "winner": -2,
                }
            )
            await asyncio.sleep(0.22)
    finally:
        cap.close()


async def _run_sim_stream(
    ws: WebSocket,
    model: ClashPolicyNet,
    ckpt_name: str,
    device: torch.device,
    opponent: str,
    delay: float,
) -> None:
    """Run continuous simulated matches and stream arena frames and heatmaps over WebSocket."""
    opp_model = model if opponent in ("self_play", "curriculum") else None
    env = ClashRoyaleSimEnv(player_deck=ACTIVE_DECK, opponent_mode=opponent, opponent_model=opp_model)
    obs, _ = env.reset()
    while True:
        if env.player_deck_template != ACTIVE_DECK:
            env = ClashRoyaleSimEnv(player_deck=ACTIVE_DECK, opponent_mode=opponent, opponent_model=opp_model)
            obs, _ = env.reset()

        c_act, tx, ty, latency_ms, out = _infer_step(model, device, obs)
        hand_before = list(env.player_hand)
        next_card = env.player_queue[0] if env.player_queue else ""
        obs, _, term, trunc, info = env.step((c_act, ty * ARENA_W + tx))

        time_rem = max(0.0, (240.0 if env.in_overtime else 180.0) - env.match_time)
        uid_pos = {e.uid: (round(e.x, 2), round(e.y, 2)) for e in env.entities}
        await ws.send_json(
            {
                "mode": "sim",
                "checkpoint": ckpt_name,
                "param_count": model.count_parameters(),
                "latency_ms": round(latency_ms, 2),
                "elixir": round(float(env.player_elixir), 2),
                "match_time": round(float(env.match_time), 1),
                "time_remaining": round(time_rem, 1),
                "is_double_elixir": bool(env.match_time >= 120.0 or env.in_overtime),
                "opponent_policy": env.active_opp_policy,
                "hand": hand_before,
                "hand_meta": _hand_metadata(hand_before),
                "ready": [env.player_elixir + 1e-6 >= get_card(c)["elixir"] for c in hand_before],
                "next_card": next_card,
                "card_action": c_act,
                "tile_x": tx,
                "tile_y": ty,
                "card_probs": [round(float(x), 3) for x in out["card_probs"][0].cpu().tolist()],
                "heatmap": out["preview_heatmap"].cpu().numpy().round(4).tolist(),
                "units": [
                    {
                        "team": e.team,
                        "name": e.name,
                        "role": get_card(e.name)["role"],
                        "is_flying": e.is_flying,
                        "x": round(e.x, 2),
                        "y": round(e.y, 2),
                        "hp": round(e.hp),
                        "max_hp": round(e.max_hp),
                        "deploying": e.deploy_timer > 0,
                        "target_pos": uid_pos.get(e.locked_uid) if e.locked_uid is not None else None,
                    }
                    for e in env.entities
                ],
                "spells": [
                    {"team": sp.team, "name": sp.name, "x": round(sp.x, 2), "y": round(sp.y, 2), "radius": sp.radius}
                    for sp in env.pending_spells
                ],
                "towers": [
                    {
                        "team": t.team,
                        "kind": t.kind,
                        "x": t.x,
                        "y": t.y,
                        "hp": round(t.hp),
                        "max_hp": round(t.max_hp),
                        "active": t.active,
                    }
                    for t in env.towers
                ],
                "crowns": [info["player_crowns"], info["enemy_crowns"]],
                "winner": info["winner"],
            }
        )
        if term or trunc:
            await asyncio.sleep(1.4)
            obs, _ = env.reset()
        await asyncio.sleep(delay)


@app.websocket("/ws/battle")
async def battle_stream(
    ws: WebSocket,
    mode: str = "sim",
    opponent: str = "curriculum",
    speed: float = 1.0,
    dry_run: bool = True,
) -> None:
    """Stream real-time tactical arena state, heatmaps, and card confidence over WebSocket."""
    if not _is_allowed_ws_origin(ws.headers.get("origin")):
        await ws.close(code=1008)
        return
    await ws.accept()
    safe_mode = mode if mode in _ALLOWED_WS_MODES else "sim"
    if opponent in OPPONENT_MODES:
        safe_opponent = opponent
    else:
        logger.warning("Unknown opponent mode %r requested; falling back to 'curriculum'", opponent[:32])
        safe_opponent = "curriculum"
    model, ckpt_name = _load_best_model()
    device = next(model.parameters()).device
    delay = max(0.05, min(0.6, 0.22 / max(speed, 0.25)))
    state = {"auto_play": not dry_run}

    async def _listen_commands() -> None:
        """Process incoming WebSocket control messages such as autoplay toggles."""
        try:
            while True:
                raw = await ws.receive_text()
                cmd = json.loads(raw)
                if isinstance(cmd, dict) and cmd.get("action") == "set_autoplay":
                    state["auto_play"] = bool(cmd.get("enabled", False))
        except (WebSocketDisconnect, json.JSONDecodeError, ValueError, RuntimeError):
            return

    listener_task = asyncio.create_task(_listen_commands())
    try:
        if safe_mode in ("real", "bluestacks"):
            await _run_real_stream(ws, model, ckpt_name, device, state)
        else:
            await _run_sim_stream(ws, model, ckpt_name, device, safe_opponent, delay)
    except WebSocketDisconnect:
        return
    finally:
        listener_task.cancel()
