"""Auto-detect Clash Royale / Google Play Games / BlueStacks window and calibrate."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2

from src.live.calibration import DEFAULT_CALIB_PATH, EmulatorCalibration, norm_box_to_pixels
from src.live.screen_capture import ScreenCapture
from src.live.win32 import enable_dpi_awareness, find_game_window

logger = logging.getLogger(__name__)
__all__ = ["find_game_window", "main"]


def _draw_overlay(frame: cv2.typing.MatLike, calib: EmulatorCalibration) -> None:
    """Draw arena, elixir bar, and hand slot overlays on calibration preview frame."""
    h, w = frame.shape[:2]
    ax1, ay1, ax2, ay2 = norm_box_to_pixels(calib.arena_norm, w, h)
    cv2.rectangle(frame, (ax1, ay1), (ax2, ay2), (0, 255, 255), 2)
    ex1, ey1, ex2, ey2 = norm_box_to_pixels(calib.elixir_bar_norm, w, h)
    cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), (255, 0, 255), 2)
    for idx, slot in enumerate(calib.hand_slots_norm):
        sx1, sy1, sx2, sy2 = norm_box_to_pixels(slot, w, h)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
        cv2.putText(frame, f"S{idx}", (sx1 + 4, sy1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def main() -> None:
    """Detect the active game window, save calibration, and write a preview overlay."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    enable_dpi_awareness()
    parser = argparse.ArgumentParser(description="Auto-calibrate Clash Royale emulator/PC window")
    parser.add_argument("--save-preview", type=Path, default=Path("runtime/calibration_preview.png"))
    args = parser.parse_args()

    found = find_game_window()
    calib = EmulatorCalibration.load(DEFAULT_CALIB_PATH)
    if found is None:
        logger.info("No Clash Royale window found. Using saved window_rect=%s", calib.window_rect)
    else:
        title, rect = found
        calib.window_rect = rect
        calib.save(DEFAULT_CALIB_PATH)
        logger.info("Detected '%s' -> saved window_rect=%s to %s", title, rect, DEFAULT_CALIB_PATH)

    cap = ScreenCapture(calib)
    frame = cap.grab_bgr()
    cap.close()
    _draw_overlay(frame, calib)
    args.save_preview.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.save_preview), frame)
    logger.info("Saved calibration overlay preview -> %s", args.save_preview)


if __name__ == "__main__":
    main()
