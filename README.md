# Autonomous Clash Royale Deep Learning Agent (`PS-AI-02`)

A compact (**690,183 trainable parameters**, strictly `<10M` limit) deep learning agent built and trained **from scratch from blank random weights** in PyTorch — zero pre-trained gameplay policies and zero external AI APIs — to play Clash Royale autonomously in real time.

---

## Key Features
* **100% From-Scratch Policy (`src/model/policy_net.py`):** Spatial `Conv2D` (`12×32×18` grid) + Scalar `MLP` (`52` features) Actor-Critic network (`690,183` params) with legal action masking, an explicit `WAIT` action for elixir patience, and a card-conditioned `18×32` spatial placement heatmap head.
* **110-Card Enriched Database (`data/cards_enriched.json`):** Built from Tournament Standard (Level 11) stats enriched with verified `hit_speed`, `speed`, `range`, `unit_count`, `splash_radius`, and crown-tower multipliers.
* **Hybrid Training Pipeline (`src/train/`):**
  * **Stage 1 — Behavioral Cloning (`train_bc.py`):** Supports real human match recordings (`.jsonl` / `.npz`) or simulator demonstrations.
  * **Stage 2 — PPO Reinforcement Learning (`train_ppo.py`):** Fast `18×32` Gymnasium simulator (`src/env/cr_sim.py`) with 4 opponent archetypes (`curriculum`, `bridge_spam`, `heavy_push`, `hog_cycle`, `balanced`) and optional auxiliary BC regularization (`--bc-data --bc-coef`).
* **Live Clash Royale Bridge (`src/live/`):** BlueStacks / LDPlayer screen capture + OpenCV HP-bar & elixir/card extractor + ADB tap controller (`dry_run` supported).
* **Live Judge Dashboard (`src/dashboard/`):** FastAPI + WebSocket UI featuring an authentic portrait Clash Royale arena, animated river/bridges, towers & unit roles, bottom 4-card hand dock + elixir bar, live `18×32` placement heatmap, card confidence bars, inference latency, and Epoch 1 → Final training curves.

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
.venv\Scripts\python.exe -m uvicorn src.dashboard.app:app --host 127.0.0.1 --port 8000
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
3. Switch the Dashboard top dropdown to **BlueStacks Live** (or pass `dry_run=false` on the WebSocket URL for live taps).

---

## Project Structure
```text
e:\coc_vit\
├── data/
│   ├── clash_royale_cards_raw.csv   # Raw Clash Royale card stats
│   └── cards_enriched.json          # 110 cards with full combat mechanics
├── src/
│   ├── env/                         # Card DB, 12x32x18 encoder, fast Gymnasium simulator
│   ├── model/policy_net.py          # Blank-weight <10M Actor-Critic network (690,183 params)
│   ├── train/                       # Behavioral Cloning, PPO, heuristics, baseline evaluator
│   ├── live/                        # Calibration, screen capture, OpenCV extractor, ADB controller
│   └── dashboard/                   # FastAPI + WebSocket live Clash Royale arena UI
├── tests/                           # Automated tests (env, model, vision, dashboard)
├── checkpoints/                     # Saved .pt checkpoints (Epoch 1, BC, Best/Latest PPO)
├── logs/                            # Training CSVs, training_curves.png, baseline_comparison.png
├── Dockerfile & docker-compose.yml
└── README.md
```
