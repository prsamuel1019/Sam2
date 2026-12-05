"""HSV thresholds, crop margins, and scaling constants for live vision extraction."""

from __future__ import annotations

TEMPLATE_SIZE: tuple[int, int] = (48, 56)
HIST_BINS: tuple[int, int] = (16, 8)
HIST_RANGES: tuple[int, int, int, int] = (0, 180, 0, 256)

ARTWORK_LEFT_MARGIN: float = 0.18
ARTWORK_RIGHT_MARGIN: float = 0.14
ARTWORK_TOP_MARGIN: float = 0.22
ARTWORK_BOTTOM_MARGIN: float = 0.14

ELIXIR_HSV_LOW: tuple[int, int, int] = (130, 80, 90)
ELIXIR_HSV_HIGH: tuple[int, int, int] = (175, 255, 255)
ELIXIR_COL_THRESHOLD: float = 40.0
ELIXIR_DEFAULT_FALLBACK: float = 5.0
ELIXIR_MAX: float = 10.0

READINESS_VIVID_SAT: int = 75
READINESS_MIN_MEAN_SAT: float = 58.0
READINESS_MIN_MEAN_VAL: float = 80.0
READINESS_MIN_VIVID_FRAC: float = 0.18
HAND_SLOTS: int = 4
DEFAULT_COOLDOWN_S: float = 1.8

MATCH_MIN_SCORE: float = 0.30
MATCH_TEMPLATE_WEIGHT: float = 0.65
MATCH_HIST_WEIGHT: float = 0.35

UNIT_BLUE_LOW: tuple[int, int, int] = (96, 145, 150)
UNIT_BLUE_HIGH: tuple[int, int, int] = (118, 255, 255)
UNIT_RED1_LOW: tuple[int, int, int] = (0, 145, 145)
UNIT_RED1_HIGH: tuple[int, int, int] = (10, 255, 255)
UNIT_RED2_LOW: tuple[int, int, int] = (166, 145, 145)
UNIT_RED2_HIGH: tuple[int, int, int] = (180, 255, 255)
UNIT_MIN_AREA: int = 14
UNIT_MIN_WIDTH: int = 7
UNIT_MAX_HEIGHT_MIN: int = 18
UNIT_HEIGHT_DIV: int = 22
UNIT_MIN_ASPECT: float = 0.75
UNIT_Y_OFFSET_PX: float = 14.0
UNIT_WIDTH_REF_FRAC: float = 0.08
UNIT_HP_REF: float = 1200.0
UNIT_HP_MIN: float = 150.0
UNIT_HP_MAX: float = 3500.0

TOWER_RED1_LOW: tuple[int, int, int] = (0, 140, 130)
TOWER_RED1_HIGH: tuple[int, int, int] = (8, 255, 255)
TOWER_RED2_LOW: tuple[int, int, int] = (166, 140, 130)
TOWER_RED2_HIGH: tuple[int, int, int] = (180, 255, 255)
TOWER_BLUE_LOW: tuple[int, int, int] = (96, 140, 130)
TOWER_BLUE_HIGH: tuple[int, int, int] = (118, 255, 255)
TOWER_MIN_FILL: float = 0.05
TOWER_MIN_PCT: float = 0.08
TOWER_FULL_FILL: float = 0.85
TOWER_ALIVE_MIN_PIXELS: int = 40
TOWER_ARENA_ACTIVE_PIXELS: int = 120

TOWER_ROI_BOXES: dict[tuple[int, str], tuple[float, float, float, float]] = {
    (1, "left"): (2.0, 5.8, 3.0, 5.2),
    (1, "right"): (12.4, 16.4, 3.0, 5.2),
    (0, "left"): (2.0, 5.8, 22.8, 25.4),
    (0, "right"): (12.4, 16.4, 22.8, 25.4),
}

TOWER_BODY_BOXES: dict[tuple[int, str], tuple[float, float, float, float]] = {
    (1, "left"): (2.2, 5.4, 4.2, 7.2),
    (1, "right"): (12.8, 16.0, 4.2, 7.2),
    (0, "left"): (2.2, 5.4, 23.5, 26.5),
    (0, "right"): (12.8, 16.0, 23.5, 26.5),
}

DEFAULT_TIME_REMAINING: float = 120.0
DOUBLE_ELIXIR_REMAINING_MAX: float = 60.0
