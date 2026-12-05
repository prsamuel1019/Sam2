# System Architecture (`coc_vit`)

## Module Map

| Package | Modules | Responsibility |
|---|---|---|
| `src/` | `spec.py`, `config.py` | Single source of truth for arena/action dimensions (`ARENA_W`, `HAND_SIZE`, `WAIT_ACTION`, etc.) and runtime settings |
| `src/env/` | `cards.py`, `build_cards_db.py`, `state_encoder.py` | Lazy-cached 110-card database (`get_card_db()`) and `12x32x18` grid + `52`-float scalar state encoding |
| `src/env/sim/` | `constants.py`, `entities.py`, `elixir.py`, `combat.py`, `targeting.py`, `spells.py`, `spawning.py`, `opponents.py`, `rewards.py`, `spaces.py`, `env.py` | Decomposed Clash Royale physics, combat, elixir generation, spell AoE, opponent archetypes, reward shaping, and Gymnasium `ClashRoyaleSimEnv` |
| `src/model/` | `policy_net.py` | From-scratch `ClashPolicyNet` (`690,183` params) configured via frozen `ModelConfig` and `PolicyInputs`: Conv2D spatial encoder, scalar MLP, card head (`5`), card-conditioned tile head (`576`), and value critic |
| `src/train/` | `heuristics.py`, `bc_data.py`, `train_bc.py`, `ppo_config.py`, `ppo_io.py`, `ppo_algo.py`, `train_ppo.py`, `eval_baselines.py` | Scripted teacher rules, BC dataset/training, PPO rollout/GAE/update pipeline, and multi-baseline evaluation |
| `src/live/` | `win32.py`, `calibration.py`, `screen_capture.py`, `vision_constants.py`, `vision_detectors.py`, `vision_templates.py`, `vision_extractor.py`, `adb_controller.py`, `auto_launcher.py`, `safe_proc.py` | Platform-guarded Win32 windowing, MSS/ADB screen capture, OpenCV board/hand/elixir extraction, and Win32/ADB card drops |
| `src/dashboard/` | `app.py`, `security.py`, `schemas.py`, `state.py`, `model_loader.py`, `frames.py`, `routes.py`, `streaming.py`, `static/` | FastAPI app factory (`create_app`), CSP/TrustedHost/CSRF/body-size middleware, WS origin & rate checks, REST endpoints, and typed ES-module arena HUD (`types.js`, `frame_view.js`, split CSS) |

## Data Flow

```mermaid
flowchart LR
    subgraph Sim["Simulator & Training"]
        CARDS["cards.py / cards_enriched.json"] --> ENV["src/env/sim (ClashRoyaleSimEnv)"]
        ENV --> ENC["state_encoder.py (12x32x18 + 52)"]
        ENC --> NET["ClashPolicyNet (690,183 params)"]
        NET --> TRAIN["train_bc.py / train_ppo.py"]
    end

    subgraph Live["Live Emulator Bridge"]
        WIN["win32.py / screen_capture.py"] --> VIS["vision_extractor.py + vision_detectors.py"]
        VIS --> ENC
        NET --> CTRL["adb_controller.py (Win32 / ADB)"]
    end

    subgraph UI["Dashboard Server & HUD"]
        ENV --> FRAMES["frames.py (ArenaFrame)"]
        VIS --> FRAMES
        FRAMES --> WS["streaming.py (/ws/battle)"]
        ROUTES["routes.py (/api/*)"] --> APP["app.py + security.py"]
        WS --> APP
        APP --> HUD["static/ (index.html, styles.css, app.js)"]
    end
```
