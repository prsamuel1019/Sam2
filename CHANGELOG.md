# Changelog

All notable changes to ClashRoyale-RL are documented in this file.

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
