"""Normalized viewport calibration for Clash Royale on Android emulators (BlueStacks/LDPlayer)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CALIB_PATH = ROOT_DIR / "data" / "calibration.json"


@dataclass
class EmulatorCalibration:
    # Region of the Clash Royale game viewport on screen (left, top, width, height in pixels)
    window_rect: tuple[int, int, int, int] = (60, 40, 540, 960)
    # ADB device serial (BlueStacks default is often 127.0.0.1:5555 or emulator-5554)
    adb_serial: str = "127.0.0.1:5555"
    adb_width: int = 1080
    adb_height: int = 1920

    # Normalized [x1, y1, x2, y2] regions inside window_rect (standard 9:16 Clash Royale layout)
    arena_norm: tuple[float, float, float, float] = (0.04, 0.13, 0.96, 0.77)
    elixir_bar_norm: tuple[float, float, float, float] = (0.24, 0.945, 0.95, 0.975)
    hand_slots_norm: tuple[tuple[float, float, float, float], ...] = (
        (0.22, 0.81, 0.38, 0.93),
        (0.40, 0.81, 0.56, 0.93),
        (0.58, 0.81, 0.74, 0.93),
        (0.76, 0.81, 0.92, 0.93),
    )

    def save(self, path: Path = DEFAULT_CALIB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CALIB_PATH) -> "EmulatorCalibration":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            window_rect=tuple(data["window_rect"]),
            adb_serial=data["adb_serial"],
            adb_width=int(data["adb_width"]),
            adb_height=int(data["adb_height"]),
            arena_norm=tuple(data["arena_norm"]),
            elixir_bar_norm=tuple(data["elixir_bar_norm"]),
            hand_slots_norm=tuple(tuple(s) for s in data["hand_slots_norm"]),
        )


def norm_box_to_pixels(box_norm: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box_norm
    return (
        int(round(x1 * width)),
        int(round(y1 * height)),
        int(round(x2 * width)),
        int(round(y2 * height)),
    )


def tile_to_adb_coords(tile_x: int, tile_y: int, calib: EmulatorCalibration) -> tuple[int, int]:
    ax1, ay1, ax2, ay2 = calib.arena_norm
    nx = ax1 + ((tile_x + 0.5) / 18.0) * (ax2 - ax1)
    ny = ay1 + ((tile_y + 0.5) / 32.0) * (ay2 - ay1)
    return int(round(nx * calib.adb_width)), int(round(ny * calib.adb_height))


def slot_to_adb_coords(slot: int, calib: EmulatorCalibration) -> tuple[int, int]:
    sx1, sy1, sx2, sy2 = calib.hand_slots_norm[slot]
    nx = 0.5 * (sx1 + sx2)
    ny = 0.5 * (sy1 + sy2)
    return int(round(nx * calib.adb_width)), int(round(ny * calib.adb_height))
