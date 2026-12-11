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

    subgraph TrainingProcess["Headless Training (Phase 2 & 3 — Implemented)"]
        NET["src/agent/network.py\nMinesweeperFCN"]
        BUF["src/agent/replay_buffer.py\nint8 Ring Buffer + D4"]
        AGT["src/agent/ddqn_agent.py\nDDQNAgent"]
        TRN["src/train.py\nHeadless Loop + CSV/TB"]
        ENV --> TRN
        NET --> AGT
        BUF --> AGT
        AGT --> TRN
        TRN --> CKPT[("checkpoints/*.pt")]
    end

    subgraph DebuggerProcess["Live Web Debugger (Phase 1.5 — Implemented; Phase 4 .pt Loader Planned)"]
        SESS["src/web/game_session.py\nGameSession + Undo + Find-Loss"]
        SRV["src/web/server.py\nFastAPI (:8000)"]
        UI["src/web/static/*\nWin95 Retro HTML/CSS/JS"]
        ENV --> SESS
        SOLV --> SESS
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

### `src/web/game_session.py` *(Phase 1.5 — Complete; Phase 4 `.pt` loader planned)*
- **`ModelEvaluator(Protocol)` & `SolverEvaluator`**: Pluggable scoring/action-selection interface wrapping `SinglePointSolver` (`"heuristic"`) and `RandomValidSolver` (`"random"`), plus `load_checkpoint_evaluator(checkpoint_path)` as a clean Phase 4 `.pt` hook (raises `FileNotFoundError` when missing or `NotImplementedError` until Phase 4; zero `torch` imports in Phase 1.5).
- **`GameSnapshot`**: Frozen dataclass storing deep copies of `board`, `mines`, `mines_placed`, `step_count`, `safe_cleared`, `status`, `reward`, `last_action`, `fatal_action`, and `env_rng_state`.
- **`GameSession`**: Wraps `MinesweeperEnv` with immutable snapshot history (`undo()` restores exact state including mine hits and recomputes `_neighbor_counts`), `step_ai(epsilon=0.0)`, `step_human(row, col)`, `find_loss(max_episodes=200)` (stops 1 move before a fatal click with `fatal_action` populated, or leaves the session intact if no loss occurs), and `get_state_payload()`.

### `src/web/server.py` *(Phase 1.5 — Complete)*
- **`create_app(checkpoints_dir=None)` & `app`**: FastAPI application with a `threading.Lock` protecting `GameSession`, `/static` mount, and REST endpoints:
  - `GET /` → `src/web/static/index.html`
  - `GET /api/checkpoints` → `{"models": ["heuristic", "random", ...sorted .pt files]}`
  - `POST /api/new-game` → optional `{rows, cols, mines, seed, model_path}`
  - `POST /api/step/ai` → optional `{epsilon}`
  - `POST /api/step/human` → `{row, col}`
  - `POST /api/history/undo` → restores previous `GameSnapshot`
  - `POST /api/find-loss` → optional `{max_episodes}` (default `200`)
- Translates domain errors cleanly: `ValueError` → `400`, `FileNotFoundError` → `404`, `NotImplementedError` → `501`.

### `src/web/static/` *(Phase 1.5 — Complete)*
- Zero-build vanilla `index.html`, `style.css`, and `app.js` styled in classic Windows 95 aesthetics (beveled `#c0c0c0` window, LED mine/step counters, smiley reset button, classic clue colors, adaptive tile sizing for `6×6` through `16×30`).
- Interactive controls: Play/Pause + Speed slider (`1–20` moves/sec), Step Forward (`→`), Undo (`←`), New Game (`N`), Find Next Loss (`L`), Q-Value Heatmap (`H`), X-Ray Mines (`X`), Top-3 badges, client-side right-click visual flags (`🚩`), hover Q-value tooltips, fatal click callout, and keyboard shortcuts (`Space`, `ArrowRight`, `ArrowLeft`, `X`, `H`, `L`, `N`, ignored when focus is in `<input>`/`<select>`).

### `src/agent/` *(Phase 2 — Complete)*
- **`src/agent/network.py` (`MinesweeperFCN(nn.Module)`)**:
  - Board-size-invariant Fully Convolutional Q-Network (`in_channels=11`, `hidden_channels=128`, `num_layers=5`): `num_layers` blocks of `Conv2d(3×3, padding=1)` + `ReLU(inplace=True)` (no pooling, no BatchNorm) followed by a `Conv2d(1×1)` head, returning flattened `(B, H * W)` Q-values. Uses Kaiming normal initialization (`relu` for trunk, `linear` for head) and zero biases.
- **`src/agent/replay_buffer.py` (`ReplayBuffer` & $D_4$ utilities)**:
  - Preallocated `int8` ring buffer (`capacity=100_000`) storing `states` (`(C, H, W)` `int8`), `next_states` (`(C, H, W)` `int8`), `actions` (`int32`), `rewards` (`float32`), and `dones` (`bool_`).
  - `encode_boards_batch(boards)` vectorizes `(B, H, W)` → `(B, 11, H, W)` `float32` on batch fetch, matching `encode_board()` bit-for-bit.
  - `apply_d4_board` & `transform_d4_action` apply joint $D_4$ dihedral symmetries (`k ∈ {0, 1, 2, 3} × flip ∈ {False, True}` for `H == W`; `k ∈ {0, 2} × flip ∈ {False, True}` for `H != W`) and compute `next_masks = (next_states == -1).reshape(B, H * W)`.
- **`src/agent/ddqn_agent.py` (`DDQNAgent` & `resolve_device`)**:
  - Resolves `"auto"` to `cuda` when available, otherwise `cpu`; wraps `online_net` and frozen `target_net` (`MinesweeperFCN`), `Adam(lr=1e-3)`, `SmoothL1Loss()`, `gamma=0.15`, `tau=0.005`, `grad_clip=1.0`, and optional `hard_sync_every`.
  - `select_action(obs, action_mask, epsilon, rng)` enforces strict valid-action masking (`-1e9` on invalid tiles, uniform draw over `np.flatnonzero(action_mask)` when exploring); `predict_q_values(obs, action_mask=None)` returns raw `(H * W,)` CPU `float32` Q-values under `torch.no_grad()`.
  - `update(batch)` computes masked Double DQN targets (`online_net` argmax masked with `-1e9`, evaluated by `target_net`, zeroing bootstrap on both `done=1` and all-masked `next_masks` states), clips gradients, and performs Polyak soft sync (or periodic hard sync).
  - `save_checkpoint(path, metadata)` writes atomically via `.tmp` + `os.replace`; `load_checkpoint(path, weights_only=...)` supports both `--init-from` (`weights_only=True`, loading `model_state_dict` into both nets with fresh optimizer/steps) and `--resume` (`weights_only=False`).

### `src/train.py` *(Phase 3 — Complete)*
- **Strict Process Decoupling:** Headless CLI entry point (`python -m src.train --config <yaml>`) with zero `src.web`, `fastapi`, or `uvicorn` imports.
- **CLI & Overrides:** Supports `--config`, `--episodes`, `--init-from` (weights-only cross-board warm-start), `--resume` (full state continuation; mutually exclusive with `--init-from`), `--device auto|cpu|cuda`, `--run-name`, `--seed`, plus optional `--eval-every`, `--eval-games`, `--checkpoint-every`, `--checkpoint-dir`, `--log-dir`, and `--tb-dir`.
- **Training & Scheduling:** Linear `epsilon` decay (`compute_epsilon`), warmup gating (`max(min_buffer_size, batch_size)`), `D_4`-augmented `ReplayBuffer.sample`, `DDQNAgent.update`, and `ReduceLROnPlateau(mode="max")` stepped on `eval_win_rate`.
- **Evaluation & Checkpoint Lifecycle:** Runs greedy `evaluate_agent` (`epsilon=0.0`) every `eval_every` episodes and always on the final target episode:
  - `checkpoints/best_<H>x<W>.pt` — updated whenever `eval_win_rate` improves.
  - `checkpoints/<run_name>_ep_<NNNNNN>.pt` — saved periodically every `checkpoint_every` episodes.
  - `checkpoints/<run_name>_latest.pt` — saved in `finally` on completion or `KeyboardInterrupt`.
- **Dual Logging Schemas:**
  - **CSV (`logs/<run_name>.csv`, always enabled):** Header `episode, total_steps, epsilon, lr, train_loss, mean_q, eval_win_rate, eval_safe_cleared_pct, eval_frontier_ratio, elapsed_sec`; appends without rewriting header on `--resume`.
  - **TensorBoard (`runs/<run_name>/`, controlled by `logging.tensorboard`):** Logs `train/*` (`epsilon`, `lr`, `episode_reward`, `episode_steps`, `buffer_size`, `loss`, `mean_q`) and `eval/*` (`win_rate`, `safe_cleared_pct`, `frontier_ratio`, `steps_per_sec`); gracefully emits a `RuntimeWarning` and continues with CSV-only logging if TensorBoard is unavailable.

### `notebooks/train_colab.ipynb` *(Phase 3 — Complete)*
- Ready-to-run Colab GPU (`T4` / `L4` / `A100`) notebook mounting optional Google Drive storage, cloning/pulling the repo, running `src/train.py` for Stage 1 (`6×6`), Stage 2 (`9×9` standalone or `--init-from best_6x6.pt`), and `--resume`, launching inline TensorBoard, plotting CSV metrics, and running zero-shot evaluation / artifact download.

---

## 3. Planned Components (Upcoming Phases)

| Component | Target Phase | Key Contract / Boundary |
|---|---|---|
| `src/web/game_session.py` (`.pt` loader) | Phase 4 | Implement `load_checkpoint_evaluator` with `MinesweeperFCN` under `torch.no_grad()` on CPU (`map_location="cpu"`) and `(path, mtime)` cache |
| `src/evaluate.py` (`.pt` & zero-shot suite) | Phase 4 | Support `--agent checkpoints/<file>.pt` and `--zero-shot-suite` across `6×6`, `9×9`, `16×16`, `16×30` |

---

## 4. Key Data Contracts

### Observation Tensor
- Shape `(11, H, W)`, `np.float32`, values in `{0.0, 1.0}`, fresh copy per step.

### Web Debugger Unified JSON Payload *(Phase 1.5 — Implemented)*
- Fields: `rows`, `cols`, `mines_total`, `step`, `status`, `reward`, `model`, `board` (`rows×cols` int), `mines` (`rows×cols` `0`/`1`), `q_values` (`rows×cols` `float | None`), `action_mask` (`rows×cols` `0`/`1`), `last_action`, `fatal_action`, `top_k` (up to 3 `{row, col, q_value}`), `metrics` (`safe_cleared`, `safe_total`), `can_undo`. `/api/find-loss` additionally returns `found_loss` and `episodes_searched`.

### Checkpoint Schema *(Phase 2 — Implemented)*
- `.pt` dict saved atomically by `DDQNAgent.save_checkpoint`:
  - `model_state_dict`: `online_net` weights
  - `target_state_dict`: `target_net` weights
  - `optimizer_state_dict`: `Adam` optimizer state
  - `config`: `{"in_channels": int, "hidden_channels": int, "num_layers": int}`
  - `hyperparams`: `{"lr": float, "gamma": float, "tau": float, "grad_clip": float, "hard_sync_every": int | None}`
  - `update_steps`: `int`
  - `metadata`: `dict` (Phase 3 populates `run_name`, `episode`, `total_steps`, `epsilon`, `lr`, `best_win_rate`, `elapsed_sec`, `board`, and `scheduler_state_dict`)
