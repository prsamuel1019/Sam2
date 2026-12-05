"""OpenCV state extractor composing elixir, readiness, template, and unit detectors."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, TypedDict

import cv2

from src.env.cards import PLAYER_DEFAULT_DECK, get_card, get_card_db
from src.env.state_encoder import ObservationInput, TowerSnapshot, UnitSnapshot, encode_observation
from src.live.vision_constants import (
    DEFAULT_COOLDOWN_S,
    DEFAULT_TIME_REMAINING,
    DOUBLE_ELIXIR_REMAINING_MAX,
    HAND_SLOTS,
    TEMPLATE_SIZE,
)
from src.live.vision_detectors import (
    CardReadinessDetector,
    ElixirReader,
    UnitDetector,
    crop_slot_artwork,
)
from src.live.vision_templates import TemplateMatcher

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

    from src.live.calibration import EmulatorCalibration

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9 ._'-]{1,40}$")
ELIXIR_EPS: float = 1e-6


class VisionObservation(TypedDict):
    """Typed observation and HUD state returned by VisionStateExtractor."""

    grid: np.ndarray
    scalars: np.ndarray
    card_mask: np.ndarray
    tile_mask: np.ndarray
    elixir: float
    hand: list[str]
    ready: list[bool]
    units: list[UnitSnapshot]
    towers: list[TowerSnapshot]


class VisionStateExtractor:
    """Composes live Clash Royale detectors into canonical 18x32 observations."""

    def __init__(
        self,
        calib: EmulatorCalibration,
        template_dir: Path | None = None,
        deck: list[str] | None = None,
    ) -> None:
        """Initialize OpenCV card template matchers, deck state, and slot cooldowns."""
        self.calib = calib
        self.template_dir = template_dir
        self.deck = list(deck or PLAYER_DEFAULT_DECK)
        self.hand = self.deck[:HAND_SLOTS]
        self.cycle_queue = self.deck[HAND_SLOTS:]
        self.elixir_reader = ElixirReader()
        self.readiness = CardReadinessDetector()
        self.matcher = TemplateMatcher(template_dir)
        self.unit_detector = UnitDetector()

    @property
    def templates(self) -> dict[str, np.ndarray]:
        """Return loaded card artwork templates."""
        return self.matcher.templates

    def reload_templates(self) -> None:
        """Reload all saved card PNG templates and color histograms."""
        self.matcher.reload()

    def save_slot_template(self, frame_bgr: np.ndarray, slot_idx: int, card_name: str) -> Path:
        """Capture the interior artwork of slot_idx (0..3) and save as a template."""
        if self.template_dir is None:
            raise ValueError("template_dir is not configured")
        if slot_idx not in (0, 1, 2, 3):
            raise ValueError("slot_idx must be 0..3")
        if card_name not in get_card_db() or not _SAFE_NAME_RE.match(card_name):
            raise ValueError(f"Unsupported card name: {card_name}")

        crop = crop_slot_artwork(frame_bgr, self.calib, slot_idx)
        if crop.size == 0:
            raise ValueError("Empty frame crop for card slot")
        self.template_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.template_dir / f"{card_name}.png"
        cv2.imwrite(str(out_path), cv2.resize(crop, TEMPLATE_SIZE))
        self.reload_templates()
        return out_path

    def set_deck(self, deck_cards: list[str]) -> None:
        """Update the active 8-card deck and reset hand tracking."""
        db = get_card_db()
        valid = [c for c in deck_cards if c in db]
        if len(valid) >= HAND_SLOTS:
            self.deck = valid[:8]
            self.hand = self.deck[:HAND_SLOTS]
            self.cycle_queue = self.deck[HAND_SLOTS:] if len(self.deck) > HAND_SLOTS else list(self.deck[:HAND_SLOTS])

    def record_played_slot(
        self, slot: int, now_ts: float | None = None, cooldown_s: float = DEFAULT_COOLDOWN_S
    ) -> None:
        """Mark slot in post-deploy cooldown and advance fallback 8-card cycle."""
        self.readiness.mark_cooldown(slot, now_ts, cooldown_s)
        if 0 <= slot < len(self.hand) and self.cycle_queue:
            played = self.hand[slot]
            self.cycle_queue.append(played)
            self.hand[slot] = self.cycle_queue.pop(0)

    def extract_elixir(self, frame_bgr: np.ndarray) -> float:
        """Read current elixir (0.0..10.0) from the bottom magenta elixir bar."""
        return self.elixir_reader.read(frame_bgr, self.calib)

    def read_card_readiness(self, frame_bgr: np.ndarray, now_ts: float | None = None) -> list[bool]:
        """Detect whether each card slot is colored/playable vs grayscale timeout/cooldown."""
        return self.readiness.detect(frame_bgr, self.calib, now_ts)

    def extract_hand_cards(self, frame_bgr: np.ndarray) -> list[str]:
        """Match each visible card slot against saved deck templates."""
        return self.matcher.match_hand(frame_bgr, self.calib, self.deck, self.hand)

    def extract_units(self, frame_bgr: np.ndarray) -> list[UnitSnapshot]:
        """Detect friendly and enemy units inside the arena."""
        return self.unit_detector.extract_units(frame_bgr, self.calib)

    def extract_towers(self, frame_bgr: np.ndarray) -> list[TowerSnapshot]:
        """Read Princess Tower HP bar fill ratios from the live arena frame."""
        return self.unit_detector.extract_towers(frame_bgr, self.calib)

    def frame_to_observation(
        self,
        frame_bgr: np.ndarray,
        time_remaining: float = DEFAULT_TIME_REMAINING,
    ) -> VisionObservation:
        """Convert a raw playfield BGR frame into canonical model tensors and HUD state."""
        elixir = self.extract_elixir(frame_bgr)
        hand = self.extract_hand_cards(frame_bgr)
        self.hand = list(hand)
        remaining = [c for c in self.deck if c not in self.hand]
        if remaining:
            self.cycle_queue = remaining
        ready = self.read_card_readiness(frame_bgr)
        units = self.extract_units(frame_bgr)
        towers = self.extract_towers(frame_bgr)

        grid, scalars, card_mask, tile_mask = encode_observation(
            ObservationInput(
                units=units,
                towers=towers,
                player_elixir=elixir,
                time_remaining=time_remaining,
                hand_cards=hand,
                is_double_elixir=(time_remaining <= DOUBLE_ELIXIR_REMAINING_MAX),
                is_overtime=False,
            )
        )
        for i in range(HAND_SLOTS):
            if i < len(ready) and not ready[i]:
                card_mask[i] = False
            elif i < len(hand) and elixir + ELIXIR_EPS >= float(get_card(hand[i])["elixir"]):
                card_mask[i] = True

        return {
            "grid": grid,
            "scalars": scalars,
            "card_mask": card_mask,
            "tile_mask": tile_mask,
            "elixir": elixir,
            "hand": hand,
            "ready": ready,
            "units": units,
            "towers": towers,
        }
