"""ADB input controller to deploy cards on BlueStacks / LDPlayer."""

from __future__ import annotations

import subprocess
import time

from src.live.calibration import EmulatorCalibration, slot_to_adb_coords, tile_to_adb_coords


class ADBController:
    """Sends calibrated card-select + tile-drop taps to Android emulator via ADB."""

    def __init__(self, calib: EmulatorCalibration, dry_run: bool = True, min_action_interval: float = 0.8) -> None:
        self.calib = calib
        self.dry_run = dry_run
        self.min_action_interval = min_action_interval
        self._last_play_ts = 0.0

    def connect(self) -> bool:
        if self.dry_run:
            return True
        res = subprocess.run(["adb", "connect", self.calib.adb_serial], capture_output=True, text=True, check=False)
        return res.returncode == 0

    def _tap(self, x: int, y: int) -> None:
        subprocess.run(
            ["adb", "-s", self.calib.adb_serial, "shell", "input", "tap", str(x), str(y)],
            capture_output=True,
            check=False,
        )

    def play_card(self, card_slot: int, tile_x: int, tile_y: int) -> bool:
        """Select card_slot (0..3) and drop at (tile_x, tile_y). Returns True if executed."""
        if card_slot not in (0, 1, 2, 3):
            return False
        now = time.perf_counter()
        if now - self._last_play_ts < self.min_action_interval:
            return False

        sx, sy = slot_to_adb_coords(card_slot, self.calib)
        tx, ty = tile_to_adb_coords(tile_x, tile_y, self.calib)
        self._last_play_ts = now

        if self.dry_run:
            return True

        self._tap(sx, sy)
        time.sleep(0.06)
        self._tap(tx, ty)
        return True
