# Autonomous Clash Royale Deep Learning Agent (`PS-AI-02`)

[![CI](https://github.com/sanjayforgit-oss/coc_vit/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjayforgit-oss/coc_vit/actions/workflows/ci.yml)

A compact (**690,183 trainable parameters**, verified via `python -c "from src.model.policy_net import ClashPolicyNet as M; print(M().count_parameters())"`, strictly `<10M` limit enforced via runtime `ValueError`) deep learning agent built and trained **from scratch from blank random weights** in PyTorch — zero pre-trained gameplay policies and zero external AI APIs — to play Clash Royale autonomously in real time.

---

## Requirement Mapping (Problem Statement → Implementation)

| Requirement | Implementation | Verification |
|---|---|---|
| From-scratch PyTorch policy (`<10M` params, no external AI APIs) | [`src/model/policy_net.py`](src/model/policy_net.py) (`690,183` params; `ValueError` budget guard preserved under `python -O`) | `python -O -c "from src.model.policy_net import ClashPolicyNet as M; print(M().count_parameters())"` & [`tests/test_model.py`](tests/test_model.py) |
| Real-time autonomous play & live mirror | [`src/live/`](src/live/) (`win32.py`, `calibration.py`, `screen_capture.py`, `vision_extractor.py`, `adb_controller.py`, `auto_launcher.py`) + `/ws/battle` | [`tests/test_vision.py`](tests/test_vision.py), [`tests/test_adb_controller.py`](tests/test_adb_controller.py), [`tests/test_screen_capture.py`](tests/test_screen_capture.py) |
| Two-stage `BC → PPO` training & simulator | [`src/env/sim/`](src/env/sim/), [`src/train/train_bc.py`](src/train/train_bc.py), [`src/train/train_ppo.py`](src/train/train_ppo.py), [`src/train/eval_baselines.py`](src/train/eval_baselines.py) | [`tests/test_env.py`](tests/test_env.py), [`tests/test_sim_subsystems.py`](tests/test_sim_subsystems.py), [`tests/test_golden_master.py`](tests/test_golden_master.py) |
| Accessible & secure dashboard UI | [`src/dashboard/`](src/dashboard/) (`app.py`, `security.py`, `routes.py`, `streaming.py`, `static/`) | [`tests/test_dashboard_api.py`](tests/test_dashboard_api.py), [`tests/test_dashboard_security.py`](tests/test_dashboard_security.py), [`tests/test_static_a11y.py`](tests/test_static_a11y.py) |
| Reproducible containers & CI gates | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml), [`pyproject.toml`](pyproject.toml), [`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`SECURITY.md`](SECURITY.md) | `ruff`, `mypy`, `pytest --cov`, `bandit -ll`, `pip-audit` |

---

## Key Features
* **100% From-Scratch Policy (`src/model/policy_net.py`):** Spatial `Conv2D` (`12×32×18` grid) + Scalar `MLP` (`52` features) Actor-Critic network (`690,183` params) with legal action masking, an explicit `WAIT` action for elixir patience, and a card-conditioned `18×32` spatial placement heatmap head.
* **110-Card Enriched Database (`data/cards_enriched.json`):** Built from Tournament Standard (Level 11) stats enriched with verified `hit_speed`, `speed`, `range`, `unit_count`, `splash_radius`, and crown-tower multipliers.
* **Hybrid Training Pipeline (`src/train/`):**
  * **Stage 1 — Behavioral Cloning (`train_bc.py`):** Supports real human match recordings (`.jsonl` / `.npz`) or simulator demonstrations.
  * **Stage 2 — PPO Reinforcement Learning (`train_ppo.py`):** Fast `18×32` Gymnasium simulator (`src/env/sim/`) supporting `OPPONENT_MODES` (`curriculum`, `self_play`, `bridge_spam`, `heavy_push`, `balanced`, `random`, `noop`) and optional auxiliary BC regularization (`--bc-data --bc-coef`).
* **Live Clash Royale Bridge (`src/live/`):** Google Play Games PC / BlueStacks / LDPlayer screen capture + OpenCV HP-bar, elixir & grayscale card timeout extractor + Win32/ADB controller (`dry_run` supported).
* **Live Accessible War Room Dashboard (`src/dashboard/`):** FastAPI + WebSocket UI (`index.html`, `styles.css`, and modular ES modules `main.js`, `state.js`, `a11y.js`, `api.js`, `canvas.js`, `hud.js`, `ws.js`) with portrait Clash Royale arena, live `18×32` placement heatmap, card confidence bars, inference latency, and baseline curves. Requires Python 3.11+.

---

## Quick Start (How Judges / Reviewers Can Run & View Everything)

### 1. Environment Setup
```powershell
# Using the existing project virtual environment (.venv)
.venv\Scripts\python.exe -m pytest tests/ -v
```
*(Or on a fresh machine / Docker: `pip install -r requirements.txt` or `docker compose up --build`.)*

### 2. Launch the Live Arena & Heatmap Dashboard
```powershell
.venv\Scripts\python.exe -m uvicorn src.dashboard.app:create_app --factory --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser to watch the trained model play live against selectable opponent archetypes, inspect the real-time `18×32` placement heatmap, card selection confidence, inference latency, and view the training & baseline comparison charts.

### 3. Run Training & Baseline Evaluation
```powershell
# Stage 1: Behavioral Cloning (from blank weights)
.venv\Scripts\python.exe -m src.train.train_bc --generate-sim-demos 80 --epochs 12 --out-ckpt checkpoints/bc_best.pt

# Stage 2: PPO Reinforcement Learning
.venv\Scripts\python.exe -m src.train.train_ppo --timesteps 100000 --num-envs 8 --lr 1.5e-4 --init-ckpt checkpoints/bc_best.pt --bc-data data/demos.npz --bc-coef 0.05

# Benchmark Random vs. Scripted vs. Epoch 1 (Blank) vs. BC vs. PPO
.venv\Scripts\python.exe -m src.train.eval_baselines --episodes 20
```
To train on recorded human matches (`.jsonl`), pass `--data path/to/human_matches.jsonl` to `train_bc.py`.

### 4. Connect to BlueStacks Live (Training Camp / Friendly Battle)
1. Enable **ADB (Android Debug Bridge)** in BlueStacks Settings → Advanced (`127.0.0.1:5555`).
2. Adjust viewport coordinates if needed in `data/calibration.json` (auto-created by `src/live/calibration.py`).
3. To enable live Win32/ADB clicks (disabled by default via fail-closed kill-switch), set `$env:ALLOW_LIVE_CONTROL = "1"` before starting the server, then switch to **Real Clash Royale Mirror** and confirm **Enable Auto-Play**.

---

## Quality Checks

```powershell
# Lint, formatting, type checking, complexity, and tests with coverage
ruff check src tests
ruff format --check src tests
python -m mypy src --ignore-missing-imports
radon cc src -n C
xenon --max-absolute B --max-modules A --max-average A src
pytest tests/ -v --cov=src --cov-branch --cov-report=term-missing --cov-fail-under=95

# Security, frontend, & parameter-budget checks
bandit -r src
pip-audit -r requirements.lock
npm run typecheck
npm run lint
npm run format:check
python -O -c "from src.model.policy_net import ClashPolicyNet as M; print(M().count_parameters())"

# Accessibility check (with dashboard running on 127.0.0.1:8000)
npx @axe-core/cli http://127.0.0.1:8000/
```

---

## Project Structure
```text
coc_vit/
├── .github/workflows/ci.yml         # Automated lint, pytest+cov, pip-audit, bandit CI
├── data/
│   ├── clash_royale_cards_raw.csv   # Raw Clash Royale card stats
│   ├── cardsInfo.csv                # Supplemental card metadata table
│   └── cards_enriched.json          # 110 cards with full combat mechanics
├── docs/
│   ├── ARCHITECTURE.md              # Subsystem map & runtime data-flow diagram
│   └── *.pptx / *.pdf               # Presentation decks
├── src/
│   ├── env/
│   │   ├── sim/                     # Modular physics, combat, elixir, spells, opponents, rewards
│   │   ├── cr_sim.py                # Backward-compatible simulator facade
│   │   ├── cards.py                 # Card DB loader and deck templates
│   │   └── state_encoder.py         # 12x32x18 spatial + 52-float scalar encoder
│   ├── model/policy_net.py          # Blank-weight <10M Actor-Critic network (690,183 params)
│   ├── train/                       # BC, PPO (ppo_config/algo/io), heuristics, baseline eval
│   ├── live/                        # win32, calibration, screen_capture, vision_*, adb_controller
│   └── dashboard/
│       ├── app.py                   # FastAPI app factory & lifespan
│       ├── security.py, schemas.py, state.py, model_loader.py, frames.py, routes.py, streaming.py
│       └── static/                  # External index.html, styles.css, app.js
├── tests/                           # Modular pytest suite + golden-master regression tests
├── scripts/                         # Windows launcher (START_CLASH_AI.bat)
├── CONTRIBUTING.md                  # Developer workflow and quality gates
├── checkpoints/                     # Saved .pt checkpoints (Epoch 1, BC, Best/Latest PPO)
├── logs/                            # Training CSVs, training_curves.png, baseline_comparison.png
├── pyproject.toml                   # Ruff, pytest, and coverage configuration
├── requirements.txt                 # Bounded runtime dependencies (+ requirements.lock / -dev.txt)
├── SECURITY.md                      # Threat model and local dashboard security controls
├── Dockerfile & docker-compose.yml  # Non-root read-only container with healthcheck
└── README.md
```
