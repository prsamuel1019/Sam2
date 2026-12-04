"""Auto-detect Clash Royale / Google Play Games / BlueStacks window and calibrate."""

from __future__ import annotations

import argparse
import ctypes
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Any

import cv2

from src.live.calibration import DEFAULT_CALIB_PATH, EmulatorCalibration, norm_box_to_pixels
from src.live.screen_capture import ScreenCapture


def find_game_window(
    keywords: tuple[str, ...] = ("Clash Royale", "Google Play Games", "BlueStacks", "LDPlayer"),
) -> tuple[str, tuple[int, int, int, int]] | None:
    """Locate the first visible matching game/emulator window and its screen rect."""
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    matches: list[tuple[str, tuple[int, int, int, int]]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd: Any, _lparam: Any) -> bool:
        """Collect title and bounds of matching visible game windows."""
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        for kw in keywords:
            if kw.lower() in title.lower():
                rect = wintypes.RECT()
                user32.GetWindowRect(hwnd, ctypes.byref(rect))
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w >= 250 and h >= 350:
                    matches.append((title, (rect.left, rect.top, w, h)))
                break
        return True

    user32.EnumWindows(_enum_cb, 0)
    return matches[0] if matches else None


def main() -> None:
    """Detect the active game window, save calibration, and write a preview overlay."""
    parser = argparse.ArgumentParser(description="Auto-calibrate Clash Royale emulator/PC window")
    parser.add_argument("--save-preview", type=Path, default=Path("logs/calibration_preview.png"))
    args = parser.parse_args()

    found = find_game_window()
    calib = EmulatorCalibration.load(DEFAULT_CALIB_PATH)
    if found is None:
        print("No Clash Royale / Google Play Games / BlueStacks window found open right now.")
        print(f"Using saved window_rect={calib.window_rect}")
    else:
        title, rect = found
        calib.window_rect = rect
        calib.save(DEFAULT_CALIB_PATH)
        print(f"Detected '{title}' -> saved window_rect={rect} to {DEFAULT_CALIB_PATH}")

    cap = ScreenCapture(calib)
    frame = cap.grab_bgr()
    cap.close()
    h, w = frame.shape[:2]

    # Draw calibration overlay boxes for visual verification
    ax1, ay1, ax2, ay2 = norm_box_to_pixels(calib.arena_norm, w, h)
    cv2.rectangle(frame, (ax1, ay1), (ax2, ay2), (0, 255, 255), 2)
    ex1, ey1, ex2, ey2 = norm_box_to_pixels(calib.elixir_bar_norm, w, h)
    cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), (255, 0, 255), 2)
    for idx, slot in enumerate(calib.hand_slots_norm):
        sx1, sy1, sx2, sy2 = norm_box_to_pixels(slot, w, h)
        cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
        cv2.putText(frame, f"S{idx}", (sx1 + 4, sy1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    args.save_preview.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.save_preview), frame)
    print(f"Saved calibration overlay preview -> {args.save_preview}")


if __name__ == "__main__":
    main()
