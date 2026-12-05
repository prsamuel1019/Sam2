# Changelog

All notable changes to ClashRoyale-RL are documented in this file.

## [0.3.0] - 2026-12-05

### Code Quality & Strictness Overhaul
- Centralized domain dimensions into `src/spec.py` (`ARENA_W`, `ARENA_H`, `NUM_TILES`, `HAND_SIZE`, `WAIT_ACTION`, `NUM_CARD_ACTIONS`, `DECK_SIZE`, `MAX_ELIXIR`, `GRID_CHANNELS`, `CARD_FEATURE_DIM`, `SCALAR_DIM`) enforced by `tests/test_spec_single_source.py`.
- Added frozen `ModelConfig` and `PolicyInputs` dataclasses in `src/model/policy_net.py` while preserving the exact `690,183` parameter count and `checkpoints/ppo_best.pt` `state_dict` compatibility.
- Eliminated `PLR2004` / `ARG002` / `PLR0913` / `PLR0917` / `RUF012` suppressions, typed `cards.py` / `build_cards_db.py` / `dashboard` / `ppo` payloads with `TypedDict` and dataclasses, and tightened Ruff complexity limits (`max-complexity = 8`, `max-statements = 30`, `max-args = 5`).
- Removed import-time side effects via lazy `@functools.cache` (`get_card_db()`, `_cached_terrain_channel()`), removed `src/env/cr_sim.py`, and switched dashboard launch to `uvicorn src.dashboard.app:create_app --factory`.
- Aligned frontend ES modules with `ArenaFrame` via `src/dashboard/static/types.js` and `frame_view.js`, split CSS into `tokens.css`, `layout.css`, `components.css`, `a11y.css`, and added `tsc --checkJs` + `eslint` + `prettier` CI checks plus `tests/test_js_contract.py` and `tests/test_quality_gates.py`.

## [0.2.0] - 2026-12-05

### Security
- Added `src/live/safe_proc.py` as the single audited subprocess boundary with strict argument validation.
- Enforced `ALLOW_LIVE_CONTROL=1` fail-closed kill-switch, per-process CSRF tokens, Origin/TrustedHost checks, per-IP rate limiting, and WebSocket concurrency/size/idle limits.
- Added `CalibrationSchema` Pydantic validation, atomic calibration writes, and `checkpoints/SHA256SUMS` integrity verification.
- Disabled `/docs`, `/redoc`, `/openapi.json` (unless `DASHBOARD_DEBUG=1`) and removed `/logs` static mount in favor of allow-listed `/api/charts/{name}`.

### Code Quality & Architecture
- Centralized paths and runtime flags in `src/config.py` and added PEP 621 `[project]` / `[project.scripts]` packaging metadata in `pyproject.toml`.
- Extracted card mechanics into `data/card_mechanics.json` and simulator types into `src/env/sim/types.py`.
- Modularized dashboard frontend into 7 JSDoc-typed ES modules (`main.js`, `state.js`, `a11y.js`, `api.js`, `canvas.js`, `hud.js`, `ws.js`).
- Added seeded `np.random.Generator` minibatch shuffling, time-limit truncation reward bootstrapping, and `MetricsLogger(..., resume=True)` in PPO training.

### Accessibility (WCAG 2.1 AA / WAI-ARIA)
- Added `Alt+P` / `Alt+H` shortcuts, manual tab activation (`ArrowLeft`/`ArrowRight` + `Enter`/`Space`), accessible top-5 heatmap table, throttled screen-reader arena summary, color-blind unit shapes (Ally Circle, Enemy Diamond), and `prefers-reduced-motion` support.

### Testing & Evidence
- Enforced `>=95%` branch coverage (`--cov-branch`), added `hypothesis` action-mask property tests, hand-computed GAE tests, Playwright E2E keyboard tests, and multi-seed `src/train/ablation.py` with 95% Wilson CIs.
