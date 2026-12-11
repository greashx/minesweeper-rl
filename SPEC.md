# Minesweeper RL Agent & Live Web Debugger (`SPEC.md`)

> **Status:** Specification confirmed. Implementation is split into self-contained phase documents under [`docs/phases/`](docs/README.md) so each phase can be developed in its own chat.

## 1. Objective & Core Architecture
Build a **Fully Convolutional Double DQN (DDQN)** agent that learns to play Minesweeper from scratch, paired with a **live local web debugger** (classic Windows 95 Minesweeper aesthetic) for interactive play, Q-value visualization, and failure analysis.

**Architectural Rule — Strict Process Decoupling:**
* **Training (`src/train.py`):** 100% headless Python/NumPy + PyTorch loop running at maximum throughput and periodically saving `.pt` checkpoints to `checkpoints/`.
* **Visualization (`src/web/server.py`):** A separate **FastAPI** server running on `http://localhost:8000` that loads saved `.pt` checkpoints on demand under `torch.no_grad()` and serves a zero-build vanilla HTML/CSS/JS frontend.

---

## 2. Confirmed Technical Decisions
* **Python & Environment:** Python 3.12 with standard `pip` + `.venv` in the repository root.
* **Hardware & Compute:** Local workstation is CPU-only (Intel Core i7-1360P); install CPU-only PyTorch locally, with automatic `cuda` device detection for external GPU training (e.g., Colab/cloud). Retain full spec model hyperparameters (`128` hidden channels, `batch_size=128`, `buffer_size=100_000`).
* **First-Click Rule:** **3×3 safe zone** around the first click (classic zero-cascade opening; falls back to single-tile exclusion only if `H * W - 9 < num_mines`).
* **Reward Edge Cases:**
  * **Move 1:** `0.0` (neutral, unless it wins immediately → `+1.0`).
  * **Subsequent moves:** Flat per-step reward regardless of BFS flood-fill count (`+0.3` frontier progress, `-0.3` blind guess, `+1.0` win, `-1.0` mine hit).
* **Training & Curriculum:** Standalone runs per board size by default, plus optional CLI flags `--init-from <ckpt.pt>` (warm-start weights on a new board size such as `6×6` → `9×9`) and `--resume <ckpt.pt>` (continue an interrupted run).
* **Experiment Logging:** Dual logging — always write lightweight local CSV logs (`logs/`) plus TensorBoard logs (`runs/`, toggleable in YAML).
* **Web UI (`http://localhost:8000`):**
  * **Visual Theme:** Classic retro Windows 95 Minesweeper aesthetic (beveled gray tiles, LED counters, smiley reset button) with high-contrast Q-value heatmap, Top-3 badges, and X-Ray mine overlay.
  * **Human + Hint QoL:** Right-clicking places client-side visual flags (ignored by the RL agent).
  * **Keyboard Shortcuts:** `Space` (play/pause), `Left`/`Right` (undo/step), `X` (X-Ray), `H` (heatmap), `L` (find next loss), `N` (new game).
  * **Find Next Loss:** Runs silent episodes (up to `N=200`) until a mine hit and stops **1 move before** the fatal click with the fatal tile highlighted.

---

## 3. Tech Stack & Repository Layout

### Tech Stack
* **Environment & RL:** Python 3.12, `numpy`, `gymnasium`, `torch`, `tensorboard`, `pyyaml`, `pytest`
* **Web Debugger:** `fastapi`, `uvicorn`, `httpx` (tests), vanilla HTML5 / CSS3 (CSS Grid) / ES6 JavaScript (no Node, npm, or bundler)

### Target Directory Structure
```text
Minesweeper/
├── checkpoints/                # Saved .pt model weights (gitignored; .gitkeep tracked)
├── configs/
│   ├── board_6x6.yaml          # Rapid smoke-test config (6x6, 5 mines)
│   └── board_9x9.yaml          # Main beginner benchmark (9x9, 10 mines)
├── docs/
│   ├── README.md               # Phase index & multi-chat workflow guide
│   └── phases/
│       ├── phase-0-bootstrap.md
│       ├── phase-1-env-baselines.md
│       ├── phase-1.5-web-debugger.md
│       ├── phase-2-fcn-ddqn.md
│       ├── phase-3-training-loop.md
│       └── phase-4-debugger-transfer.md
├── src/
│   ├── env/
│   │   ├── minesweeper_env.py  # Headless Gymnasium env (11-ch tensor, BFS flood fill, masks)
│   │   └── solvers.py          # Random valid agent + deterministic single-point baseline
│   ├── agent/
│   │   ├── network.py          # Board-size-invariant Fully Convolutional Q-Network
│   │   ├── replay_buffer.py    # Compact int8 ring buffer + D4 dihedral symmetry transforms
│   │   └── ddqn_agent.py       # Masked epsilon-greedy, Double DQN update, target sync
│   ├── web/
│   │   ├── server.py           # FastAPI routes, checkpoint loader, static file mount
│   │   ├── game_session.py     # Live env state, undo history stack, inference wrapper
│   │   └── static/
│   │       ├── index.html      # Win95 controls, board grid, diagnostic HUD
│   │       ├── style.css       # Win95 beveled tiles, Q-value heatmap tinting, X-Ray styling
│   │       └── app.js          # REST calls, auto-play loop, shortcuts, hover tooltips, flags
│   ├── train.py                # Headless training loop, checkpointing, periodic eval
│   └── evaluate.py             # Fixed-seed multi-board eval (6x6, 9x9, zero-shot 16x16/16x30)
├── tests/
│   ├── test_env.py             # Env edge cases, check_env compliance, masking invariants
│   ├── test_web.py             # FastAPI route & GameSession undo/find-loss tests
│   └── test_agent.py           # Shape checks, D4 transforms, masked TD targets, overfit check
├── pyproject.toml
├── README.md
└── SPEC.md
```

---

## 4. Technical Specification

### 4.1 Environment (`MinesweeperEnv`)
* **Observation Tensor:** `np.float32` of shape `(11, H, W)` (always return distinct copies per step to satisfy Gymnasium `check_env` and prevent replay-buffer aliasing):
  * Channel `0`: Binary mask of unrevealed tiles.
  * Channels `1–9`: One-hot encoding of revealed numbers `0` through `8`.
  * Channel `10`: Binary **frontier mask** (unrevealed tiles adjacent to at least one revealed number).
* **Action Space & Masking:**
  * `Discrete(H * W)` mapping action index `a` to `(a // W, a % W)`.
  * Click-to-reveal only (no flagging actions in the RL action space).
  * Expose boolean/binary `info["action_mask"]` of valid (unrevealed) tiles. Mask invalid tiles with `-1e9` prior to both action selection and Bellman target calculation.
* **Gameplay Mechanics:**
  * Deferred mine placement after the first click guaranteeing a **3×3 mine-free zone** around the first click.
  * Iterative BFS zero-cascade uncovering for `0`-valued cells.
* **Reward Structure:**

| Event | Reward | Purpose |
|---|---|---|
| **Win** (all safe tiles cleared) | `+1.0` | Primary objective |
| **Mine Hit** (terminal loss) | `-1.0` | Penalize mine clicks |
| **Move 1** (safe opening, non-winning) | `0.0` | Neutral opening step |
| **Frontier Progress** (safe tile touching a revealed number) | `+0.3` | Flat reward per step for logical deduction |
| **Blind Guess** (safe tile with zero revealed neighbors, after move 1) | `-0.3` | Discourage random clicking away from known info |

### 4.2 Model & Training (`src/agent/`)
* **Network Architecture (Fully Convolutional, Board-Size Invariant):**
  * 5× `Conv2d(kernel_size=3, padding=1, out_channels=128)` + `ReLU` (no pooling, no BatchNorm).
  * Output head: `Conv2d(128, 1, kernel_size=1)` flattened to `(B, H * W)` Q-values.
  * Receptive field `11×11`; generalizes zero-shot to arbitrary `(H, W)` dimensions.
* **Compact Replay Buffer & Symmetry Augmentation:**
  * Store raw `int8` board states (`-1` hidden, `0..8` revealed) in a ring buffer (`100,000` transitions) and encode to `(11, H, W)` `float32` on batch fetch.
  * Apply random **$D_4$ dihedral symmetry transformations** (4 rotations × 2 reflections) jointly to `(state, action, next_state, next_mask)` during sampling.
* **DDQN Hyperparameter Baseline:**

| Parameter | Default | Notes |
|---|---|---|
| **Discount Factor ($\gamma$)** | `0.15` | Low $\gamma$ stabilizes local credit assignment |
| **Loss Function** | Huber (`SmoothL1Loss`) | Clips outlier TD errors |
| **Optimizer / LR** | Adam (`1e-3` -> `1e-4`) | Decay on plateau; grad clipping `max_norm=1.0` |
| **Batch Size** | `128` | Full GPU-ready default |
| **Hidden Channels** | `128` | 5 conv layers |
| **Replay Buffer** | `100,000` | Compact `int8` ring buffer |
| **Target Sync** | Soft update ($\tau = 0.005$) | Optional hard copy every `1,000` steps |
| **Exploration ($\epsilon$)** | `1.0` -> `0.01` | Sample strictly from valid `action_mask` cells |

### 4.3 Live FastAPI Web Debugger (`src/web/`)
* **REST API Endpoints:**

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serves `static/index.html` |
| `/api/checkpoints` | `GET` | Lists `.pt` files in `checkpoints/` plus `random` and `heuristic` baselines |
| `/api/new-game` | `POST` | Resets env with `{rows, cols, mines, seed, model_path}` and returns initial state |
| `/api/step/ai` | `POST` | Runs one greedy (or $\epsilon$-greedy) forward pass, steps env, pushes to history |
| `/api/step/human` | `POST` | Executes manual click `{row, col}` and recomputes updated AI Q-values (hint mode) |
| `/api/history/undo` | `POST` | Pops one step from the session history stack |
| `/api/find-loss` | `POST` | Runs up to `N=200` silent episodes until a mine hit and positions session 1 move before the fatal click |

* **Unified JSON Response Schema:**
```json
{
  "rows": 9,
  "cols": 9,
  "step": 14,
  "status": "playing",
  "reward": 0.3,
  "board": [[-1, 1, 0]],
  "mines": [[1, 0, 0]],
  "q_values": [[-0.82, null, null]],
  "action_mask": [[1, 0, 0]],
  "last_action": {"row": 3, "col": 4, "q_value": 0.41},
  "fatal_action": null,
  "top_k": [
    {"row": 2, "col": 5, "q_value": 0.44},
    {"row": 4, "col": 4, "q_value": 0.39},
    {"row": 1, "col": 6, "q_value": 0.12}
  ],
  "metrics": {"safe_cleared": 38, "safe_total": 71}
}
```
