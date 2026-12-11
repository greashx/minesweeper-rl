# System Architecture (`ARCHITECTURE.md`)

> **Living Document:** Update this file at the end of every phase whenever modules, interfaces, data contracts, or component boundaries change.

## 1. High-Level Overview

Minesweeper RL is architected around **strict process decoupling** between high-throughput headless RL training and an interactive local web debugger:

```mermaid
flowchart LR
    subgraph EnvLayer["Environment & Evaluation (Phase 1 — Implemented)"]
        ENV["src/env/minesweeper_env.py\nMinesweeperEnv + encode_board"]
        SOLV["src/env/solvers.py\nRandomValidSolver / SinglePointSolver"]
        EVAL["src/evaluate.py\nevaluate_agent + CLI"]
        ENV --> EVAL
        SOLV --> EVAL
    end

    subgraph TrainingProcess["Headless Training (Phases 2–3 — Planned)"]
        NET["src/agent/network.py\nMinesweeperFCN"]
        BUF["src/agent/replay_buffer.py\nint8 Ring Buffer + D4"]
        AGT["src/agent/ddqn_agent.py\nDDQNAgent"]
        TRN["src/train.py\nHeadless Loop + CSV/TB"]
        ENV -.-> TRN
        NET --> AGT
        BUF --> AGT
        AGT --> TRN
        TRN --> CKPT[("checkpoints/*.pt")]
    end

    subgraph DebuggerProcess["Live Web Debugger (Phases 1.5 & 4 — Planned)"]
        SESS["src/web/game_session.py\nGameSession + Undo + Find-Loss"]
        SRV["src/web/server.py\nFastAPI (:8000)"]
        UI["src/web/static/*\nWin95 Retro HTML/CSS/JS"]
        ENV -.-> SESS
        SOLV -.-> SESS
        CKPT -. "torch.no_grad()\nmap_location=cpu" .-> SESS
        SESS --> SRV
        SRV --> UI
    end
```

---

## 2. Implemented Components

### `src/env/minesweeper_env.py` *(Phase 1 — Complete)*
- **`MinesweeperEnv(gymnasium.Env)`**:
  - **Board State:** `board` (`int8`, shape `(H, W)`, `-1` = hidden, `0..8` = revealed clue), `mines` (`bool_`, shape `(H, W)`), lazy mine placement on Move 1 with a **3×3 safe zone** around the first click (gracefully falling back to single-tile exclusion if `H * W - 9 < num_mines`).
  - **Observation Space:** `Box(0.0, 1.0, shape=(11, H, W), dtype=np.float32)` via `encode_board(board)` (always returns a fresh copy):
    - `ch 0`: unrevealed mask (`board == -1`)
    - `ch 1..9`: one-hot revealed clues `0..8`
    - `ch 10`: frontier mask (`compute_frontier_mask(board)` — hidden cells with ≥1 revealed 8-neighbor)
  - **Action Space:** `Discrete(H * W)` mapping `a -> (a // W, a % W)`. Invalid/already-revealed clicks are safely no-oped (`reward=0.0`, `info["invalid_action"]=True`).
  - **Info Dict Contract:** `action_mask` (`(H*W,)` `int8`), `board` (copy), `status` (`"playing" | "won" | "lost"`), `safe_cleared`, `safe_total`, `was_frontier`.
  - **Reward Function:** Win `+1.0`, Mine `-1.0`, Move 1 `0.0`, subsequent frontier click `+0.3` (flat per step), subsequent blind guess `-0.3`.
- **Reusable Pure-NumPy Utilities:** `NEIGHBOR_OFFSETS`, `compute_frontier_mask(board)`, `encode_board(board)` — designed to be shared directly with `ReplayBuffer` in Phase 2 and `GameSession` in Phase 1.5.

### `src/env/solvers.py` *(Phase 1 — Complete)*
- **`MinesweeperSolver(Protocol)`**: Shared interface with `select_action(board, action_mask, rng=None) -> int` and `score_actions(board, action_mask) -> np.ndarray[(H, W), object]`.
- **`RandomValidSolver`**: Uniform sampler over `action_mask == 1`; scores valid cells `0.0`, revealed cells `None`.
- **`SinglePointSolver`**: Fixed-point deterministic single-point constraint solver (infers guaranteed mines and safe tiles from revealed clues; falls back to frontier then random valid). Scores cells so the Phase 1.5 web UI can preview heatmaps/Top-3 before PyTorch is introduced.

### `src/evaluate.py` *(Phase 1 — Complete; `.pt` support in Phase 4)*
- **`BOARD_PRESETS`**: `6x6` (5 mines), `9x9` (10), `16x16` (40), `16x30` (99).
- **`evaluate_agent(agent_fn, rows, cols, num_mines, num_games=500, seed=42)`**: Deterministic fixed-seed harness returning `win_rate`, `mean_safe_cleared_pct`, `frontier_click_ratio`, `steps_per_sec`, and episode counters.

### `configs/` *(Phase 1 — Complete)*
- `configs/board_6x6.yaml` and `configs/board_9x9.yaml`: Board geometry, full DDQN hyperparameters (`hidden_channels=128`, `batch_size=128`, `buffer_size=100_000`, `gamma=0.15`, `lr=1e-3 -> 1e-4`, `tau=0.005`, `eps=1.0 -> 0.01`), evaluation cadence, and dual CSV/TensorBoard logging config.

---

## 3. Planned Components (Upcoming Phases)

| Component | Target Phase | Key Contract / Boundary |
|---|---|---|
| `src/web/game_session.py` | Phase 1.5 (+ Phase 4 `.pt` loader) | Wraps `MinesweeperEnv`, immutable undo snapshot stack, pluggable solver/model scorer, `find_loss(max_episodes=200)` stopping 1 move before fatal click |
| `src/web/server.py` + `static/*` | Phase 1.5 | FastAPI on `:8000`, 7 REST endpoints, zero-build Win95 retro UI with Q-heatmap, Top-3, X-Ray, client-side visual flags, keyboard shortcuts |
| `src/agent/network.py` | Phase 2 | `MinesweeperFCN`: 5× `Conv2d(128, 3×3, pad=1)` + `ReLU`, `Conv2d(128, 1, 1×1)` → `(B, H*W)` (no pooling, no BatchNorm; board-size invariant) |
| `src/agent/replay_buffer.py` | Phase 2 | `int8` ring buffer (`100k`), on-the-fly `encode_board`, joint $D_4$ dihedral symmetry augmentation |
| `src/agent/ddqn_agent.py` | Phase 2 | Masked $\epsilon$-greedy & Double DQN target (`-1e9` masking), `SmoothL1Loss`, Adam + grad clip `1.0`, soft sync ($\tau=0.005$), portable `.pt` checkpoints |
| `src/train.py` | Phase 3 | Headless training loop, `--init-from` (weights-only) & `--resume` (full state), auto CUDA/CPU, CSV (`logs/`) + TensorBoard (`runs/`) |

---

## 4. Key Data Contracts

### Observation Tensor
- Shape `(11, H, W)`, `np.float32`, values in `{0.0, 1.0}`, fresh copy per step.

### Web Debugger Unified JSON Payload *(Phase 1.5+)*
- Fields: `rows`, `cols`, `mines_total`, `step`, `status`, `reward`, `model`, `board`, `mines`, `q_values`, `action_mask`, `last_action`, `fatal_action`, `top_k`, `metrics` (`safe_cleared`, `safe_total`), `can_undo`.

### Checkpoint Schema *(Phase 2+)*
- `.pt` dict saved by `DDQNAgent.save_checkpoint`: `model_state_dict`, `target_state_dict`, `optimizer_state_dict`, `config` (`in_channels`, `hidden_channels`, `num_layers`), and `metadata` (`episode`, `total_steps`, `epsilon`, `best_win_rate`).
