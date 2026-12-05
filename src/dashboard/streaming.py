"""WebSocket battle streaming handlers with rate, size, concurrency, and CSRF controls."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from src.config import CKPT_DIR, TEMPLATE_DIR, Settings
from src.dashboard.frames import StepInference, build_real_frame, build_sim_frame, infer_step
from src.dashboard.model_loader import load_best_model
from src.dashboard.security import get_csrf_token, is_allowed_ws_origin
from src.dashboard.state import DeckStore, get_ws_deck_store
from src.env.cr_sim import OPPONENT_MODES, ClashRoyaleSimEnv
from src.env.sim.types import Observation
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration
from src.live.screen_capture import ScreenCapture
from src.live.vision_extractor import VisionStateExtractor
from src.model.policy_net import ClashPolicyNet
from src.spec import ARENA_W, WAIT_ACTION

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_WS_MODES: frozenset[str] = frozenset({"sim", "real", "bluestacks"})
REAL_TICK_DELAY: float = 0.22  # ~4.5 fps to match Clash Royale's ~5-frame action window
SIM_RESET_PAUSE: float = 1.4  # pause between matches so the UI can render the final state
MAX_WS_CLIENTS: int = 4
MAX_WS_CMD_BYTES: int = 1024  # cap inbound JSON control messages at 1 KiB
WS_CMD_RATE_LIMIT: int = 10
WS_CMD_WINDOW_SEC: float = 1.0
WS_IDLE_TIMEOUT_SEC: float = 120.0

_WS_SEMAPHORE = asyncio.Semaphore(MAX_WS_CLIENTS)


@dataclass
class StreamState:
    """Mutable per-connection stream state shared between command listener and loop."""

    auto_play: bool = False
    last_activity: float = 0.0


def _live_control_allowed() -> bool:
    """Return True only when ALLOW_LIVE_CONTROL=1 is explicitly enabled on the server."""
    return Settings.from_env().allow_live_control


async def _handle_autoplay_cmd(ws: WebSocket, cmd: dict[str, object], state: StreamState) -> None:
    """Handle set_autoplay command with server kill-switch, CSRF check, and audit log."""
    enabled = bool(cmd.get("enabled", False))
    if enabled and not _live_control_allowed():
        await ws.send_json({"error": "live_control_disabled"})
        logger.warning("Blocked set_autoplay enable request because ALLOW_LIVE_CONTROL!=1")
        return
    token = str(cmd.get("csrf_token", ""))
    if not token or not secrets.compare_digest(token, get_csrf_token()):
        await ws.send_json({"error": "invalid_csrf"})
        logger.warning("Rejected set_autoplay with invalid CSRF token")
        return
    state.auto_play = enabled
    logger.warning("Live auto-play changed to enabled=%s", enabled)


async def _listen_commands(ws: WebSocket, state: StreamState) -> None:
    """Process bounded incoming WebSocket control messages with rate & size limits."""
    cmd_times: deque[float] = deque()
    try:
        while True:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=WS_IDLE_TIMEOUT_SEC)
            now = time.monotonic()
            state.last_activity = now
            if len(raw.encode("utf-8")) > MAX_WS_CMD_BYTES:
                await ws.close(code=1009)
                return
            while cmd_times and now - cmd_times[0] > WS_CMD_WINDOW_SEC:
                cmd_times.popleft()
            if len(cmd_times) >= WS_CMD_RATE_LIMIT:
                await ws.send_json({"error": "rate_limited"})
                continue
            cmd_times.append(now)
            cmd = json.loads(raw)
            if isinstance(cmd, dict) and cmd.get("action") == "set_autoplay":
                await _handle_autoplay_cmd(ws, cmd, state)
    except (TimeoutError, WebSocketDisconnect, json.JSONDecodeError, ValueError, RuntimeError):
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
    if inf.card_action != WAIT_ACTION and (cap.last_window_info is not None or ctrl.dry_run):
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
    state: StreamState,
) -> None:
    """Capture frames from the live game window, run inference, and stream HUD updates."""
    store: DeckStore = get_ws_deck_store(ws)
    template_dir: Path = getattr(ws.app.state, "template_dir", TEMPLATE_DIR)
    calib = EmulatorCalibration.load()
    cap = ScreenCapture(calib, auto_detect_window=True)
    extractor = VisionStateExtractor(calib, template_dir=template_dir, deck=store.get_deck())
    ctrl = ADBController(calib, dry_run=not state.auto_play, input_mode="win32")
    bundle = (model, ckpt_name, device, model.count_parameters())
    try:
        while True:
            ctrl.dry_run = not (state.auto_play and _live_control_allowed())
            active_deck = store.get_deck()
            if extractor.deck != active_deck:
                extractor.set_deck(active_deck)
            try:
                payload = await asyncio.to_thread(_step_real_frame, cap, extractor, ctrl, bundle, state.auto_play)
                ctrl.sync_window_mode(cap.last_window_info)
                await ws.send_json(payload)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("Live stream frame skipped: %s", exc)
            await asyncio.sleep(REAL_TICK_DELAY)
    finally:
        cap.close()


def _copy_obs(obs: Observation) -> Observation:
    """Return an isolated Observation copy with copied NumPy arrays for worker-thread safety."""
    return {
        "grid": np.asarray(obs["grid"], dtype=np.float32).copy(),
        "scalars": np.asarray(obs["scalars"], dtype=np.float32).copy(),
        "card_mask": np.asarray(obs["card_mask"], dtype=bool).copy(),
        "tile_mask": np.asarray(obs["tile_mask"], dtype=bool).copy(),
    }


def _step_sim_frame(
    env: ClashRoyaleSimEnv,
    obs: Observation,
    model_bundle: tuple[ClashPolicyNet, str, torch.device, int],
) -> tuple[dict[str, object], Observation, bool, bool]:
    """Run one sim inference + physics step in a worker thread and build HUD frame."""
    model, ckpt_name, device, param_count = model_bundle
    hand_before = list(env.player_hand)
    next_card = env.player_queue[0] if env.player_queue else ""
    inf = infer_step(
        model,
        device,
        np.asarray(obs["grid"], dtype=np.float32),
        np.asarray(obs["scalars"], dtype=np.float32),
        np.asarray(obs["card_mask"], dtype=bool),
        np.asarray(obs["tile_mask"], dtype=bool),
    )
    next_obs, _, term, trunc, info = env.step((inf.card_action, inf.tile_y * ARENA_W + inf.tile_x))
    payload = build_sim_frame(
        env,
        hand_before,
        next_card,
        inf,
        (ckpt_name, param_count),
        (int(info["player_crowns"]), int(info["enemy_crowns"]), int(info["winner"])),
    )
    return dict(payload), _copy_obs(next_obs), term, trunc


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
    bundle = (model, ckpt_name, device, model.count_parameters())
    while True:
        payload, obs_next, term, trunc = await asyncio.to_thread(_step_sim_frame, env, _copy_obs(obs), bundle)
        obs = obs_next
        await ws.send_json(payload)
        if term or trunc:
            await asyncio.sleep(SIM_RESET_PAUSE)
            obs, _ = env.reset()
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
    mode: str = Query(default="sim", max_length=32),
    opponent: str = Query(default="curriculum", max_length=32),
    speed: float = Query(default=1.0, ge=0.25, le=4.0),
    dry_run: bool = True,
) -> None:
    """Stream real-time tactical arena state, heatmaps, and card confidence over WebSocket."""
    safe_mode = mode if mode in ALLOWED_WS_MODES else "sim"
    require_origin = (not dry_run) or safe_mode in ("real", "bluestacks")
    if not math.isfinite(speed) or not is_allowed_ws_origin(ws.headers.get("origin"), require_origin=require_origin):
        await ws.close(code=1008)
        return
    if _WS_SEMAPHORE.locked():
        await ws.close(code=1013)
        return
    await _WS_SEMAPHORE.acquire()
    try:
        await ws.accept()
        safe_opponent = _resolve_opponent(opponent)
        ckpt_dir: Path = getattr(ws.app.state, "ckpt_dir", CKPT_DIR)
        model, ckpt_name = load_best_model(ckpt_dir)
        device = next(model.parameters()).device
        delay = max(0.05, min(0.6, REAL_TICK_DELAY / max(speed, 0.25)))
        initial_auto = (not dry_run) and _live_control_allowed()
        state = StreamState(auto_play=initial_auto, last_activity=time.monotonic())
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
    finally:
        _WS_SEMAPHORE.release()
