"""WebSocket battle streaming handlers for simulator and live Clash Royale mirror."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import torch
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.dashboard.frames import StepInference, build_real_frame, build_sim_frame, infer_step
from src.dashboard.model_loader import load_best_model
from src.dashboard.security import is_allowed_ws_origin
from src.dashboard.state import DeckStore, get_ws_deck_store
from src.env.cr_sim import OPPONENT_MODES, ClashRoyaleSimEnv
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration
from src.live.screen_capture import ScreenCapture
from src.live.vision_extractor import VisionStateExtractor
from src.model.policy_net import ClashPolicyNet

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_WS_MODES: frozenset[str] = frozenset({"sim", "real", "bluestacks"})
REAL_TICK_DELAY: float = 0.22
SIM_RESET_PAUSE: float = 1.4
WAIT_SLOT: int = 4
_ROOT: Path = Path(__file__).resolve().parents[2]
_TEMPLATE_DIR: Path = _ROOT / "data" / "card_templates"
_CKPT_DIR: Path = _ROOT / "checkpoints"


async def _listen_commands(ws: WebSocket, state: dict[str, bool]) -> None:
    """Process incoming WebSocket control messages such as autoplay toggles."""
    try:
        while True:
            raw = await ws.receive_text()
            cmd = json.loads(raw)
            if isinstance(cmd, dict) and cmd.get("action") == "set_autoplay":
                state["auto_play"] = bool(cmd.get("enabled", False))
    except (WebSocketDisconnect, json.JSONDecodeError, ValueError, RuntimeError):
        return


def _step_real_frame(
    cap: ScreenCapture,
    extractor: VisionStateExtractor,
    ctrl: ADBController,
    model_bundle: tuple[ClashPolicyNet, str, torch.device, int],
    auto_play: bool,
) -> dict[str, object]:
    """Capture one live frame, run inference, optionally click, and return payload."""
    model, ckpt_name, device, param_count = model_bundle
    frame_bgr = cap.grab_bgr(crop_playfield=True)
    ctrl.detected_playfield = getattr(cap, "last_playfield_rect", None)
    obs = extractor.frame_to_observation(frame_bgr)
    inf: StepInference = infer_step(model, device, obs["grid"], obs["scalars"], obs["card_mask"], obs["tile_mask"])
    executed = False
    if inf.card_action != WAIT_SLOT and (cap.last_window_info is not None or ctrl.dry_run):
        executed = ctrl.play_card(inf.card_action, inf.tile_x, inf.tile_y)
    if executed and auto_play:
        extractor.record_played_slot(inf.card_action)
    win_title = cap.last_window_info["title"] if cap.last_window_info else "No Clash Royale window found"
    next_card = extractor.cycle_queue[0] if extractor.cycle_queue else ""
    return dict(
        build_real_frame(
            obs,
            next_card,
            inf,
            (ckpt_name, param_count),
            (win_title, cap.last_window_info is not None, auto_play, executed),
        )
    )


async def _run_real_stream(
    ws: WebSocket,
    model: ClashPolicyNet,
    ckpt_name: str,
    device: torch.device,
    state: dict[str, bool],
) -> None:
    """Capture frames from the live game window, run inference, and stream HUD updates."""
    store: DeckStore = get_ws_deck_store(ws)
    template_dir: Path = getattr(ws.app.state, "template_dir", _TEMPLATE_DIR)
    calib = EmulatorCalibration.load()
    cap = ScreenCapture(calib, auto_detect_window=True)
    extractor = VisionStateExtractor(calib, template_dir=template_dir, deck=store.get_deck())
    ctrl = ADBController(calib, dry_run=not state["auto_play"], input_mode="win32")
    bundle = (model, ckpt_name, device, model.count_parameters())
    try:
        while True:
            ctrl.dry_run = not state["auto_play"]
            active_deck = store.get_deck()
            if extractor.deck != active_deck:
                extractor.set_deck(active_deck)
            try:
                payload = await asyncio.to_thread(_step_real_frame, cap, extractor, ctrl, bundle, state["auto_play"])
                ctrl.sync_window_mode(cap.last_window_info)
                await ws.send_json(payload)
            except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover
                logger.warning("Live stream frame skipped: %s", exc)  # pragma: no cover
            await asyncio.sleep(REAL_TICK_DELAY)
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
    store = get_ws_deck_store(ws)
    opp_model = model if opponent in ("self_play", "curriculum") else None
    env = ClashRoyaleSimEnv(player_deck=store.get_deck(), opponent_mode=opponent, opponent_model=opp_model)
    obs, _ = env.reset()
    param_count = model.count_parameters()
    while True:
        hand_before = list(env.player_hand)
        next_card = env.player_queue[0] if env.player_queue else ""
        inf = infer_step(model, device, obs["grid"], obs["scalars"], obs["card_mask"], obs["tile_mask"])
        obs, _, term, trunc, info = env.step((inf.card_action, inf.tile_y * 18 + inf.tile_x))
        payload = build_sim_frame(
            env,
            hand_before,
            next_card,
            inf,
            (ckpt_name, param_count),
            (int(info["player_crowns"]), int(info["enemy_crowns"]), int(info["winner"])),
        )
        await ws.send_json(payload)
        if term or trunc:
            await asyncio.sleep(SIM_RESET_PAUSE)  # pragma: no cover
            obs, _ = env.reset()  # pragma: no cover
        await asyncio.sleep(delay)


def _resolve_opponent(opponent: str) -> str:
    """Validate requested opponent against OPPONENT_MODES with logged fallback."""
    if opponent in OPPONENT_MODES:
        return opponent
    logger.warning("Unknown opponent mode %r requested; falling back to 'curriculum'", opponent[:32])
    return "curriculum"


@router.websocket("/ws/battle")
async def battle_stream(
    ws: WebSocket,
    mode: str = "sim",
    opponent: str = "curriculum",
    speed: float = 1.0,
    dry_run: bool = True,
) -> None:
    """Stream real-time tactical arena state, heatmaps, and card confidence over WebSocket."""
    if not is_allowed_ws_origin(ws.headers.get("origin")):
        await ws.close(code=1008)
        return
    await ws.accept()
    safe_mode = mode if mode in ALLOWED_WS_MODES else "sim"
    safe_opponent = _resolve_opponent(opponent)
    ckpt_dir: Path = getattr(ws.app.state, "ckpt_dir", _CKPT_DIR)
    model, ckpt_name = load_best_model(ckpt_dir)
    device = next(model.parameters()).device
    delay = max(0.05, min(0.6, REAL_TICK_DELAY / max(speed, 0.25)))
    state: dict[str, bool] = {"auto_play": not dry_run}
    listener_task = asyncio.create_task(_listen_commands(ws, state))
    try:
        if safe_mode in ("real", "bluestacks"):
            await _run_real_stream(ws, model, ckpt_name, device, state)
        else:
            await _run_sim_stream(ws, model, ckpt_name, device, safe_opponent, delay)
    except WebSocketDisconnect:
        return
    finally:
        listener_task.cancel()
