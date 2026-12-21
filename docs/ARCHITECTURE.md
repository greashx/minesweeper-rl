# System Architecture (`ARCHITECTURE.md`)

> **Living Document:** Update this file at the end of every phase whenever modules, interfaces, data contracts, or component boundaries change.

## 1. High-Level Overview

Minesweeper RL is architected around **strict process decoupling** between high-throughput headless RL training and an interactive local web debugger:

```mermaid
flowchart LR
    subgraph EnvLayer["Environment & Evaluation (Phase 1 & 4 — Complete)"]
        ENV["src/env/minesweeper_env.py\nMinesweeperEnv + encode_board"]
        SOLV["src/env/solvers.py\nRandomValidSolver / SinglePointSolver"]
        EVAL["src/evaluate.py\nevaluate_agent + Zero-Shot CLI"]
        ENV --> EVAL
        SOLV --> EVAL
    end

    subgraph TrainingProcess["Headless Training (v1–v5 — Complete)"]
        NET["src/agent/network.py\nFCN / ResNet / GNResNet / LNResNet / Dual-Head"]
        BUF["src/agent/replay_buffer.py\nint8 Ring Buffer + D4"]
        AGT["src/agent/ddqn_agent.py\nDDQNAgent + Batched D4 TTA"]
        TRN["src/train.py (DDQN)\nsrc/train_v3.py (Dense Self-Play)"]
        ENV --> TRN
        NET --> AGT
        BUF --> AGT
        AGT --> TRN
        TRN --> CKPT[("checkpoints/*.pt")]
    end

    subgraph DebuggerProcess["Live Web Debugger (Phase 1.5 & 4 — Complete)"]
        SESS["src/web/game_session.py\nGameSession + .pt Hot-Reload + Find-Loss"]
        SRV["src/web/server.py\nFastAPI (:8000)"]
        UI["src/web/static/*\nWin95 Retro HTML/CSS/JS"]
        ENV --> SESS
        SOLV --> SESS
        CKPT -- "torch.no_grad()\nmap_location=cpu" --> SESS
        CKPT -- "lazy torch.load()" --> EVAL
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

### `src/evaluate.py` *(Phase 1 & 4 — Complete)*
- **`BOARD_PRESETS` & `BOARD_ORDER`**: `6x6` (5 mines), `9x9` (10), `16x16` (40), `16x30` (99).
- **`evaluate_agent(agent_fn, rows, cols, num_mines, num_games=500, seed=42)`**: Deterministic fixed-seed harness returning `win_rate`, `mean_safe_cleared_pct`, `frontier_click_ratio`, `steps_per_sec`, and episode counters (standalone CLI `--games` defaults to `1000`).
- **`.pt` Checkpoint & Zero-Shot Suite Support:** Lazily loads `MinesweeperFCN` via `load_checkpoint_agent` / `load_checkpoint_policy` (`--device auto|cpu|cuda`) under `torch.no_grad()` while preserving top-level `torch`-free imports. Supports `--agent <path.pt>`, `--boards <preset ...>`, and `--zero-shot-suite` (`run_zero_shot_suite` / `format_zero_shot_table`) comparing the agent against `heuristic` and `random` across `6×6`, `9×9`, `16×16`, and `16×30`.

### `configs/` *(Phase 1 & Fine-Tuning — Complete)*
- `configs/board_6x6.yaml` and `configs/board_9x9.yaml`: Board geometry, full DDQN hyperparameters (`in_channels=11`, `hidden_channels=128`, `batch_size=128`, `buffer_size=100_000`, `gamma=0.15`, `lr=1e-3 -> 1e-4`, `tau=0.005`, `eps=1.0 -> 0.01`, `eps_decay_episodes=8000` on `6×6` and `35000` on `9×9`, `lr_schedule=plateau`, `lr_gate_on_eps_floor=true`), fixed-seed `eval_games=500`, and dual CSV/TensorBoard logging config.
- `configs/finetune_9x9.yaml`: Fine-tuning schedule from a converged `9×9` checkpoint (`finetune=true`, `episodes=120_000`, `min_buffer_size=15_000` warm-up, `lr=1e-4 -> 3e-5` via monotonic `cosine`, `eps=0.015 -> 0.01`, `eval_games=500`).
- `configs/polish_9x9.yaml`: Stage 4 stabilization & polishing config (`finetune=true`, `episodes=100_000`, `buffer_size=500_000`, `min_buffer_size=20_000`, `lr=3e-5 -> 5e-6` cosine, `ema_decay=0.999`, `mine_sample_ratio=0.15`, `eps=0.04 -> 0.03`, `eval_games=500`).
- `configs/board_16x16.yaml` & `configs/board_16x30.yaml`: Stage 5 curriculum configs (`16×16` 40 mines, `30_000` eps, `lr: 1e-4 -> 1e-5`; `16×30` 99 mines, `50_000` eps, `lr: 5e-5 -> 5e-6`) with `buffer_size=500_000`, `train_every=4`, `use_amp=true`, `ema_decay=0.999`, `mine_sample_ratio=0.15`, and `eval_games=200`.
- `configs/v2_resnet_9x9.yaml`, `configs/v2_resnet_16x16.yaml`, & `configs/v2_resnet_16x30.yaml`: v2 Deep Residual FCN (`arch: resnet`, `in_channels: 12` with global mine-density channel, `num_layers: 8` residual blocks = `35×35` RF, `gamma: 0.30`, `buffer_size=500_000`, `use_amp=true`, `ema_decay=0.999`, `mine_sample_ratio=0.15`).
- `configs/v3_gn_resnet_universal.yaml`, `configs/v3_1_ln_resnet_universal.yaml`, `configs/v4_gn_resnet_xl.yaml`, & `configs/v5_dual_head_universal.yaml`: Universal multi-size dense self-play configs (`12`-ch, `GroupNorm`/`LayerNorm2d` residual FCNs with global/frontier-masked context, 4–6 parallel buckets, cosine LR + warmup, EMA `0.999–0.9995`, optional `rollout_temp=0.35`, and v5 `dual_head: true` gated Monte Carlo `win_head`).

### `src/web/game_session.py` *(Phase 1.5 & 4 — Complete)*
- **`ModelEvaluator(Protocol)`, `SolverEvaluator` & `CheckpointEvaluator`**: Pluggable scoring/action-selection interface wrapping `SinglePointSolver` (`"heuristic"`), `RandomValidSolver` (`"random"`), and `CheckpointEvaluator` for `.pt` checkpoints.
- **`load_checkpoint_evaluator(checkpoint_path)`**: Lazily imports `torch` and `MinesweeperFCN` (keeping module import `torch`-free), loads weights on CPU (`map_location="cpu"`, `torch.no_grad()`, `.eval()`), validates checkpoint schemas (raising `FileNotFoundError` when missing or `ValueError` when corrupt), and caches evaluators keyed by resolved path with `(mtime_ns, file_size)` validation plus `clear_checkpoint_cache()`.
- **Single-Entry Board Pass Cache & Hot-Reloading:** `CheckpointEvaluator` caches the most recent `(board.shape, board.tobytes())` Q-map so paired `score_actions` + `select_action` calls share one CPU forward pass, and `GameSession._refresh_evaluator_if_needed()` hot-reloads updated `.pt` files automatically before `step_ai`, `step_human`, and `find_loss`.
- **`GameSnapshot` & `GameSession`**: Immutable snapshot history (`undo()` restores exact state including mine hits and recomputes `_neighbor_counts`), `step_ai(epsilon=0.0)`, `step_human(row, col)`, `find_loss(max_episodes=200)` (stops 1 move before a fatal click with `fatal_action` populated, or leaves the session intact if no loss occurs), and `get_state_payload()`.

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

### `src/web/static/` *(Phase 1.5 & 4 — Complete)*
- Zero-build vanilla `index.html`, `style.css`, and `app.js` styled in classic Windows 95 aesthetics (beveled `#c0c0c0` window, LED mine/step counters, smiley reset button, classic clue colors, adaptive tile sizing for `6×6` through `16×30`).
- Interactive controls: Play/Pause + Speed slider (`1–20` moves/sec), Step Forward (`→`), Undo (`←`), New Game (`N`), Find Next Loss (`L`), Refresh Checkpoints (`↻`), Q-Value Heatmap (`H` with `span > 1e-6` flat-board guard), X-Ray Mines (`X`), Top-3 badges, client-side right-click visual flags (`🚩`), viewport-clamped hover Q-value tooltips (3 decimal places + Top-3 rank), fatal click callout, and keyboard shortcuts (`Space`, `ArrowRight`, `ArrowLeft`, `X`, `H`, `L`, `N`, ignored when focus is in `<input>`/`<select>`).

### `src/agent/` *(Phase 2 — Complete)*
- **`src/agent/network.py` (`MinesweeperFCN`, `MinesweeperResNetFCN`, `MinesweeperGNResNet`, `MinesweeperLNResNet`, `combine_safety_and_win_scores`, `build_network`)**:
  - **v1 (`arch="fcn"`):** `MinesweeperFCN` (`in_channels=11`, `hidden_channels=128`, `num_layers=5`) — 5× `Conv2d(3×3, padding=1)` + `ReLU` + `1×1` head (`11×11` RF, 603K params).
  - **v2 (`arch="resnet"`):** `MinesweeperResNetFCN` (`in_channels=12`, `hidden_channels=128`, `num_blocks=8`) — `3×3` stem + `8` `ResidualBlock`s (17 convs, `35×35` RF, 2.38M params) + `1×1` head.
  - **v3 / v4 (`arch="gn_resnet"`):** `MinesweeperGNResNet` (`GroupNorm(8)` + `SiLU` + zero-init residual tail + spatial mean global context on odd blocks; `1.82M` for `C=128, L=6` and `5.43M` for `v4-XL C=192, L=8`).
  - **v3.1 (`arch="ln_resnet"`):** `MinesweeperLNResNet` (`LayerNorm2d` per-pixel normalization + frontier-masked context pooling, `1.82M` params, mathematically invariant to blank board area).
  - **v5 (`dual_head=True`):** Adds zero-initialized Monte Carlo `win_head` + gated tie-breaker `combine_safety_and_win_scores` (bypasses `win_head` whenever $\max P(\text{safe}) \ge 0.99$; activates $\log P(\text{safe}) + \alpha \log P(\text{win})$ only on forced guesses).
- **`src/agent/replay_buffer.py` (`ReplayBuffer` & $D_4$ utilities)**:
  - Preallocated `int8` ring buffer (`capacity=100_000` default, expandable to `500_000`) storing `states`, `next_states`, `actions`, `rewards`, and `dones`, with optional on-the-fly 12th global mine-density channel (`include_mine_density=True`, zero extra RAM).
  - Maintains O(1) swap-remove slot tracking (`_mine_slots`, `_slot_to_mine_pos`, `mine_count`) for terminal mine-hit transitions (`done and reward <= -0.5`) so `sample(..., mine_sample_ratio=0.15)` can oversample lethal patterns without linear scans.
  - `encode_boards_batch(boards)` vectorizes `(B, H, W)` → `(B, 11, H, W)` `float32` on batch fetch, matching `encode_board()` bit-for-bit.
  - `apply_d4_board` & `transform_d4_action` apply joint $D_4$ dihedral symmetries (`k ∈ {0, 1, 2, 3} × flip ∈ {False, True}` for `H == W`; `k ∈ {0, 2} × flip ∈ {False, True}` for `H != W`) and compute `next_masks = (next_states == -1).reshape(B, H * W)`.
- **`src/agent/ddqn_agent.py` (`DDQNAgent` & `resolve_device`)**:
  - Resolves `"auto"` to `cuda` when available, otherwise `cpu`; wraps `online_net`, frozen `target_net`, and optional frozen `ema_net` (`ema_decay=0.999`, updated via `sync_ema()` after each optimizer step) using `MinesweeperFCN`, `Adam(lr=1e-3)`, `SmoothL1Loss()`, `gamma=0.15`, `tau=0.005`, `grad_clip=1.0`, optional `hard_sync_every`, and optional CUDA mixed precision (`use_amp=True` running conv passes under `bfloat16`/`float16` autocast while keeping `-1e9` masking, Bellman targets, and `SmoothL1Loss` in `float32`).
  - `select_action(obs, action_mask, epsilon, rng, *, use_ema=False, tta=False)` enforces strict valid-action masking (`-1e9` on invalid tiles, uniform draw over `np.flatnonzero(action_mask)` when exploring) and optional batched $D_4$ Test-Time Augmentation (`tta=True`, averaging 8 symmetries on square boards or 4 on rectangular); `predict_q_values(obs, action_mask=None, *, use_ema=False, tta=False)` returns raw `(H * W,)` CPU `float32` Q-values under `torch.no_grad()`.
  - `update(batch)` computes masked Double DQN targets (`online_net` argmax masked with `-1e9`, evaluated by `target_net`, zeroing bootstrap on both `done=1` and all-masked `next_masks` states), clips gradients, performs Polyak soft sync (or periodic hard sync), and updates `ema_net` when enabled.
  - `save_checkpoint(path, metadata, *, use_ema_as_model=False)` writes atomically via `.tmp` + `os.replace` (optionally serializing `ema_net` as `model_state_dict` for best checkpoints while storing `ema_state_dict`); `load_checkpoint(path, weights_only=...)` supports both `--init-from` (`weights_only=True`) and `--resume` (`weights_only=False`, restoring `ema_state_dict` when present).

### `src/train.py` *(Phase 3 & Fine-Tuning — Complete)*
- **Strict Process Decoupling:** Headless CLI entry point (`python -m src.train --config <yaml>`) with zero `src.web`, `fastapi`, or `uvicorn` imports.
- **CLI & Overrides:** Supports `--config`, `--episodes`, `--extra-episodes`, `--init-from` (weights-only cross-board warm-start), `--resume` (full state continuation; mutually exclusive with `--init-from`), `--finetune` (resets LR/scheduler/epsilon for post-convergence fine-tuning while preserving online + target + Adam curvature state), `--buffer-size`, `--ema-decay`, `--mine-sample-ratio`, `--train-every`, `--amp`/`--no-amp`, `--lr`, `--lr-min`, `--lr-schedule (plateau|cosine)`, `--eps-start`, `--eps-end`, `--eps-decay-episodes`, `--min-buffer-size`/`--warmup-steps`, `--device auto|cpu|cuda`, `--run-name`, `--seed`, plus `--eval-every`, `--eval-games`, `--checkpoint-every`, `--checkpoint-dir`, `--log-dir`, and `--tb-dir`.
- **Training & Scheduling:** Linear `epsilon` decay (`compute_epsilon`), replay buffer warm-up gating (`max(min_buffer_size, batch_size)` transitions collected before updates start), `D_4`-augmented `ReplayBuffer.sample` with optional `mine_sample_ratio` oversampling, `DDQNAgent.update` (with optional `ema_net` tracking), and either $\epsilon$-gated `ReduceLROnPlateau(mode="max")` or monotonic `CosineAnnealingLR`.
- **Evaluation & Checkpoint Lifecycle:** Runs greedy `evaluate_agent` (`epsilon=0.0`, using `ema_net` when `ema_decay` is enabled) every `eval_every` episodes (relative to `start_episode` in `--finetune` mode) and always on the final target episode:
  - `checkpoints/best_<H>x<W>.pt` & `checkpoints/<run_name>_best.pt` — updated whenever `eval_win_rate` improves (serializing `ema_net` as `model_state_dict` when EMA is enabled).
  - `checkpoints/<run_name>_ep_<NNNNNN>.pt` — saved periodically every `checkpoint_every` episodes.
  - `checkpoints/<run_name>_latest.pt` — saved in `finally` on completion or `KeyboardInterrupt`.
- **Dual Logging Schemas:**
  - **CSV (`logs/<run_name>.csv`, always enabled):** Header `episode, total_steps, epsilon, lr, train_loss, mean_q, eval_win_rate, eval_safe_cleared_pct, eval_frontier_ratio, elapsed_sec`; appends without rewriting header on `--resume`.
  - **TensorBoard (`runs/<run_name>/`, controlled by `logging.tensorboard`):** Logs `train/*` (`epsilon`, `lr`, `episode_reward`, `episode_steps`, `buffer_size`, `mine_buffer_count`, `loss`, `mean_q`) and `eval/*` (`win_rate`, `safe_cleared_pct`, `frontier_ratio`, `steps_per_sec`); gracefully emits a `RuntimeWarning` and continues with CSV-only logging if TensorBoard is unavailable.

### `src/train_v3.py` *(v3 / v3.1 / v4 / v5 Universal Dense Self-Play — Complete)*
- Vectorized multi-size trainer supervising every unrevealed cell via strictly proper weighted BCE (`frontier_weight=1.0`, `interior_weight=0.15`), optional v5 Monte Carlo episode-outcome `win_head` loss (`win_loss_weight=0.25`) with joint $D_4$ board+action augmentation, temperature-scaled softmax exploration (`rollout_temp`), staggered domain-randomized buckets, EMA evaluation across 5 fixed-seed boards (`9×9`, `16×16`, `16×30`, unseen `12×20`, unseen `24×24`), and single-head → dual-head `--init-from` warm-starting.

### `notebooks/` *(Complete)*
- `notebooks/train_colab.ipynb`: v1 Colab GPU (`T4` / `L4` / `A100`) notebook covering Stages 1–5 (`6×6`, `9×9`, fine-tune, polish, `16×16` → `16×30` curriculum).
- `notebooks/train_v2_colab.ipynb`: v2 Residual FCN (`12`-ch) curriculum + Option 1 $D_4$ TTA benchmark.
- `notebooks/train_v5_colab.ipynb`: `v3`/`v4` 500-game Standard vs. TTA benchmark, `v3.1` (`ln_resnet`) training, and `v5` Dual-Head training (warm-start & from-scratch) + 5-board evaluation.

---

## 3. Planned Components (All Phases Complete)

All Phase 0–4 components (`MinesweeperEnv`, baseline solvers, `MinesweeperFCN`, $D_4$ `ReplayBuffer`, `DDQNAgent`, `src/train.py`, `src/evaluate.py` zero-shot CLI, and the FastAPI Win95 Web Debugger with `.pt` hot-reloading) are implemented and verified.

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
  - `hyperparams`: `{"lr": float, "gamma": float, "tau": float, "grad_clip": float, "hard_sync_every": int | None, "ema_decay": float | None, "use_amp": bool}`
  - `ema_state_dict`: optional `ema_net` weights (present when `ema_decay` is enabled)
  - `update_steps`: `int`
  - `metadata`: `dict` (Phase 3+ populates `run_name`, `episode`, `total_steps`, `epsilon`, `lr`, `lr_schedule`, `finetune`, `ema_decay`, `mine_sample_ratio`, `train_every`, `use_amp`, `weights_source`, `best_win_rate`, `elapsed_sec`, `board`, and `scheduler_state_dict`)
