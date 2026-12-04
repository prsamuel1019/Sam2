"""FastAPI + WebSocket Live Battle, Placement Heatmap, and Training Metrics Dashboard."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.env.cards import get_card
from src.env.cr_sim import ClashRoyaleSimEnv
from src.env.state_encoder import ARENA_W
from src.live.adb_controller import ADBController
from src.live.calibration import EmulatorCalibration
from src.live.screen_capture import ScreenCapture
from src.live.vision_extractor import VisionStateExtractor
from src.model.policy_net import ClashPolicyNet

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
LOGS_DIR = ROOT_DIR / "logs"
CKPT_DIR = ROOT_DIR / "checkpoints"

app = FastAPI(title="Clash Royale From-Scratch AI Dashboard")
LOGS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/logs", StaticFiles(directory=str(LOGS_DIR)), name="logs")


def _load_best_model() -> tuple[ClashPolicyNet, str]:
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


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status():
    model, ckpt_name = _load_best_model()
    eval_path = LOGS_DIR / "baseline_eval.json"
    baselines = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else []
    return JSONResponse(
        {
            "checkpoint": ckpt_name,
            "param_count": model.count_parameters(),
            "param_budget": 10_000_000,
            "device": f"cuda ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "cpu",
            "baselines": baselines,
            "has_training_curves": (LOGS_DIR / "training_curves.png").exists(),
            "has_baseline_chart": (LOGS_DIR / "baseline_comparison.png").exists(),
        }
    )


def _hand_metadata(hand: list[str]) -> list[dict[str, object]]:
    items = []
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


@app.websocket("/ws/battle")
async def battle_stream(
    ws: WebSocket,
    mode: str = "sim",
    opponent: str = "curriculum",
    speed: float = 1.0,
    dry_run: bool = True,
):
    await ws.accept()
    model, ckpt_name = _load_best_model()
    device = next(model.parameters()).device
    delay = max(0.05, min(0.6, 0.22 / max(speed, 0.25)))

    try:
        if mode == "bluestacks":
            calib = EmulatorCalibration.load()
            cap = ScreenCapture(calib)
            extractor = VisionStateExtractor(calib, template_dir=ROOT_DIR / "data" / "card_templates")
            ctrl = ADBController(calib, dry_run=dry_run)
            ctrl.connect()
            try:
                while True:
                    frame = cap.grab_bgr()
                    obs = extractor.frame_to_observation(frame)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        g = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
                        s = torch.from_numpy(obs["scalars"]).unsqueeze(0).to(device)
                        cm = torch.from_numpy(obs["card_mask"]).unsqueeze(0).bool().to(device)
                        tm = torch.from_numpy(obs["tile_mask"]).unsqueeze(0).bool().to(device)
                        out = model.predict_with_heatmap(g, s, cm, tm, deterministic=True)
                    latency_ms = (time.perf_counter() - t0) * 1000.0

                    c_act = int(out["card_action"][0])
                    t_act = int(out["tile_action"][0])
                    tx, ty = t_act % ARENA_W, t_act // ARENA_W
                    executed = ctrl.play_card(c_act, tx, ty) if c_act != 4 else False

                    hand = list(obs["hand"])
                    await ws.send_json(
                        {
                            "mode": "bluestacks",
                            "checkpoint": ckpt_name,
                            "param_count": model.count_parameters(),
                            "latency_ms": round(latency_ms, 2),
                            "elixir": round(float(obs["elixir"]), 2),
                            "match_time": 0.0,
                            "time_remaining": 180.0,
                            "is_double_elixir": False,
                            "opponent_policy": "Live Training Camp",
                            "hand": hand,
                            "hand_meta": _hand_metadata(hand),
                            "next_card": "",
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
                            "towers": [],
                            "crowns": [0, 0],
                            "winner": -2,
                        }
                    )
                    await asyncio.sleep(delay)
            finally:
                cap.close()
        else:
            env = ClashRoyaleSimEnv(opponent_mode=opponent)
            obs, _ = env.reset()
            while True:
                t0 = time.perf_counter()
                with torch.no_grad():
                    g = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
                    s = torch.from_numpy(obs["scalars"]).unsqueeze(0).to(device)
                    cm = torch.from_numpy(obs["card_mask"]).unsqueeze(0).bool().to(device)
                    tm = torch.from_numpy(obs["tile_mask"]).unsqueeze(0).bool().to(device)
                    out = model.predict_with_heatmap(g, s, cm, tm, deterministic=True)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                c_act = int(out["card_action"][0])
                t_act = int(out["tile_action"][0])
                tx, ty = t_act % ARENA_W, t_act // ARENA_W

                hand_before = list(env.player_hand)
                next_card = env.player_queue[0] if env.player_queue else ""
                obs, _, term, trunc, info = env.step((c_act, t_act))

                time_rem = max(0.0, (240.0 if env.in_overtime else 180.0) - env.match_time)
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
    except WebSocketDisconnect:
        return
