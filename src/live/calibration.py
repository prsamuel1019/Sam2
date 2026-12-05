"""9:16 playfield cropping, calibration persistence, and coordinate mapping helpers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.live.win32 import WindowInfo, find_clash_window

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CALIB_PATH = ROOT_DIR / "data" / "calibration.json"
SAFE_SERIAL_RE = re.compile(r"^[A-Za-z0-9.:_-]{1,64}$")

__all__ = [
    "DEFAULT_CALIB_PATH",
    "SAFE_SERIAL_RE",
    "EmulatorCalibration",
    "WindowInfo",
    "compute_playfield_rect",
    "detect_playfield_rect",
    "find_clash_window",
    "norm_box_to_pixels",
    "slot_to_adb_coords",
    "slot_to_playfield_norm",
    "tile_to_adb_coords",
    "tile_to_playfield_norm",
]


@dataclass
class EmulatorCalibration:
    """Saved window rect, ADB endpoint, and normalized UI bounding boxes."""

    window_rect: tuple[int, int, int, int] = (60, 40, 540, 960)
    adb_serial: str = "127.0.0.1:5555"
    adb_width: int = 1080
    adb_height: int = 1920
    arena_norm: tuple[float, float, float, float] = (0.055, 0.095, 0.945, 0.775)
    elixir_bar_norm: tuple[float, float, float, float] = (0.270, 0.955, 0.940, 0.988)
    hand_slots_norm: tuple[tuple[float, float, float, float], ...] = (
        (0.23, 0.815, 0.39, 0.935),
        (0.42, 0.815, 0.58, 0.935),
        (0.60, 0.815, 0.76, 0.935),
        (0.79, 0.815, 0.95, 0.935),
    )

    def save(self, path: Path = DEFAULT_CALIB_PATH) -> None:
        """Persist calibration settings to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CALIB_PATH) -> EmulatorCalibration:
        """Load calibration settings from JSON or write defaults if absent."""
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        data = json.loads(path.read_text(encoding="utf-8"))
        wr = data["window_rect"]
        an = data["arena_norm"]
        eb = data["elixir_bar_norm"]
        return cls(
            window_rect=(int(wr[0]), int(wr[1]), int(wr[2]), int(wr[3])),
            adb_serial=str(data["adb_serial"]),
            adb_width=int(data["adb_width"]),
            adb_height=int(data["adb_height"]),
            arena_norm=(float(an[0]), float(an[1]), float(an[2]), float(an[3])),
            elixir_bar_norm=(float(eb[0]), float(eb[1]), float(eb[2]), float(eb[3])),
            hand_slots_norm=tuple(
                (float(s[0]), float(s[1]), float(s[2]), float(s[3])) for s in data["hand_slots_norm"]
            ),
        )


def compute_playfield_rect(win_w: int, win_h: int) -> tuple[int, int, int, int]:
    """Return (x0, y0, pw, ph) of the 9:16 Clash Royale playfield inside any window."""
    if win_w <= round(win_h * 0.72):
        return 0, 0, win_w, win_h
    pw = round(win_h * (9.0 / 16.0))
    x0 = max(0, (win_w - pw) // 2)
    return x0, 0, pw, win_h


def detect_playfield_rect(frame_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the active 9:16 playfield inside wide windows with sidebars or letterboxing."""
    if frame_bgr.size == 0:
        return 0, 0, 0, 0
    fh, fw = frame_bgr.shape[:2]
    x0, y0, pw, ph = compute_playfield_rect(fw, fh)
    if fw <= pw + 4:
        return x0, y0, pw, ph
    band = frame_bgr[fh // 8 : (7 * fh) // 8]
    bright = band.mean(axis=(0, 2)) > 12.0 if band.ndim == 3 else band.mean(axis=0) > 12.0
    padded = np.concatenate(([False], bright, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2)
    if len(edges) == 0:
        return x0, y0, pw, ph
    idx = int(np.argmax(edges[:, 1] - edges[:, 0]))
    span_start, span_end = int(edges[idx, 0]), int(edges[idx, 1])
    if span_end - span_start < max(pw // 4, 1):
        return x0, y0, pw, ph
    shifted_x = max(0, min(fw - pw, (span_start + span_end) // 2 - pw // 2))
    return shifted_x, 0, pw, fh


def norm_box_to_pixels(
    box_norm: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Convert normalized [x1, y1, x2, y2] coordinates to integer pixel bounds."""
    x1, y1, x2, y2 = box_norm
    return round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)


def tile_to_playfield_norm(tile_x: int, tile_y: int, calib: EmulatorCalibration) -> tuple[float, float]:
    """Map an 18x32 arena tile index to normalized playfield coordinates."""
    ax1, ay1, ax2, ay2 = calib.arena_norm
    nx = ax1 + ((max(0, min(17, tile_x)) + 0.5) / 18.0) * (ax2 - ax1)
    ny = ay1 + ((max(0, min(31, tile_y)) + 0.5) / 32.0) * (ay2 - ay1)
    return nx, ny


def slot_to_playfield_norm(slot: int, calib: EmulatorCalibration) -> tuple[float, float]:
    """Return normalized center coordinates of hand slot 0..3."""
    sx1, sy1, sx2, sy2 = calib.hand_slots_norm[max(0, min(3, slot))]
    return 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)


def tile_to_adb_coords(tile_x: int, tile_y: int, calib: EmulatorCalibration) -> tuple[int, int]:
    """Map an 18x32 arena tile index to ADB screen pixel coordinates."""
    nx, ny = tile_to_playfield_norm(tile_x, tile_y, calib)
    return round(nx * calib.adb_width), round(ny * calib.adb_height)


def slot_to_adb_coords(slot: int, calib: EmulatorCalibration) -> tuple[int, int]:
    """Map hand slot 0..3 to ADB screen pixel coordinates."""
    nx, ny = slot_to_playfield_norm(slot, calib)
    return round(nx * calib.adb_width), round(ny * calib.adb_height)
