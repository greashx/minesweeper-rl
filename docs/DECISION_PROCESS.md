# Decision Process & Architecture Decision Records (`DECISION_PROCESS.md`)

> **Living Document:** Whenever a phase introduces a non-trivial design choice, trade-off, bugfix with architectural impact, or deviation from `SPEC.md`, record a new ADR entry here before closing the phase.

---

## ADR-001: Strict Process Decoupling (Headless Training vs. Web Debugger)
- **Phase:** Phase 0 (Specification)
- **Decision:** Keep RL training (`src/train.py`) 100% headless with zero UI/web dependencies, communicating with the FastAPI web debugger (`src/web/server.py`) exclusively through `.pt` checkpoint files on disk.
- **Rationale:** Maximizes training throughput (especially on external GPUs/Colab) and prevents UI rendering or HTTP I/O from blocking or crashing long training runs. Checkpoints can be inspected live on CPU (`torch.no_grad()`, `map_location="cpu"`) while training runs elsewhere.
- **Alternatives Considered:** Embedded Pygame/Tkinter live viewer inside the training loop (rejected: slows down training, breaks headless cloud/Colab runs).

## ADR-002: Python 3.12 `.venv`, Phased Dependencies, and External-GPU Hyperparameters
- **Phase:** Phase 0 (Environment Setup)
- **Decision:** Standardize on Python 3.12 with `pip` + `.venv` in the workspace root. Install core/web/dev deps first for Phases 1 & 1.5, and install CPU-only PyTorch + TensorBoard at the start of Phase 2. Keep full GPU-scale defaults (`hidden_channels=128`, `batch_size=128`, `buffer_size=100_000`) in YAML configs with automatic `cuda`/`cpu` device selection.
- **Rationale:** Local machine has Python 3.14 (default) and Python 3.12, with an Intel Core i7-1360P and no NVIDIA GPU. Python 3.12 avoids wheel compatibility gaps for `torch`/`gymnasium`, while keeping full 128-channel defaults ensures configs transfer directly to external GPU training (Colab/cloud) without retuning.
- **Alternatives Considered:** Downscaling defaults to 64 channels for local CPU training (rejected: user plans to train `9×9` on an external GPU).

## ADR-003: 3×3 Safe First Click & Reward Edge Cases
- **Phase:** Phase 0–1 (Environment Design)
- **Decision:**
  1. Guarantee a **3×3 mine-free zone** around the first click (classic zero-cascade opening), with a graceful fallback to single-tile exclusion only if `H * W - 9 < num_mines`.
  2. Assign **Move 1** a neutral reward of `0.0` (unless it immediately wins → `+1.0`).
  3. Assign **flat per-step rewards** on subsequent moves (`+0.3` frontier progress, `-0.3` blind guess, `+1.0` win, `-1.0` mine hit) regardless of how many cells a BFS zero-cascade uncovers.
- **Rationale:** A 3×3 safe opening immediately exposes a playable frontier rather than forcing blind guesses on moves 2–3. Keeping Move 1 neutral prevents arbitrary reward bias on an empty board, and flat step rewards keep Q-value targets well-scaled and stable under $\gamma = 0.15$.
- **Alternatives Considered:** Single-tile safe first click; tile-count-scaled flood-fill rewards (rejected: introduces high reward variance).

## ADR-004: Board-Size-Invariant FCN + Compact `int8` Replay Buffer with $D_4$ Symmetry
- **Phase:** Phase 0 (Model Architecture)
- **Decision:** Use a 5-layer Fully Convolutional Network (`Conv2d(128, 3×3, padding=1)` + `ReLU`, no pooling, no BatchNorm, 1×1 output head) paired with an `int8` board replay buffer that encodes `(11, H, W)` tensors on the fly and applies random $D_4$ dihedral symmetries during batch sampling.
- **Rationale:** No fully connected layers or pooling means the same weights run zero-shot on `6×6`, `9×9`, `16×16`, and `16×30`. Omitting BatchNorm prevents non-stationary batch statistics from destabilizing bootstrapped Q-targets. Storing raw `int8` boards cuts RAM by ~44× compared to float32 `(11, H, W)` tensors, and $D_4$ symmetry gives 8× effective data augmentation.

## ADR-005: Standalone Training with `--init-from` / `--resume` & Dual Logging
- **Phase:** Phase 0 (Training & Observability)
- **Decision:** Treat each board size as a standalone training run by default, while supporting `--init-from <ckpt.pt>` (weights-only warm-start across board sizes, e.g., `6×6` → `9×9`) and `--resume <ckpt.pt>` (full state continuation). Log metrics to **both** lightweight CSV (`logs/`) and TensorBoard (`runs/`, toggleable in YAML).
- **Rationale:** Keeps `train.py` simple and reproducible while still enabling curriculum transfer and cloud-session recovery. CSV logs are trivially inspectable/plottable anywhere without needing a running TensorBoard server.

## ADR-006: Classic Windows 95 Web Debugger UX & Pre-Fatal Find-Loss
- **Phase:** Phase 0 (Web Debugger UX)
- **Decision:**
  - Style the FastAPI debugger in classic Windows 95 Minesweeper aesthetics (beveled gray tiles, LED counters, smiley reset button) on port `8000`.
  - Allow right-clicking in Human + Hint mode to place client-side visual flags (strictly ignored by the RL agent).
  - Have `/api/find-loss` stop **1 move before** the fatal mine click and highlight the fatal tile (`fatal_action`).
- **Rationale:** Classic Win95 visuals make tile clues immediately readable; client-side flags improve human playability without polluting the RL action space; landing 1 move before the fatal click lets the user immediately inspect the exact Q-values and Top-3 alternatives that caused the mistake without manually pressing Undo.

## ADR-007: Anchoring `/env/` in `.gitignore`
- **Phase:** Phase 1 (Git Hygiene — commit `9a395ac`)
- **Decision:** Anchor `env/` as `/env/` in `.gitignore`.
- **Rationale:** An unanchored `env/` pattern accidentally ignored the Python package `src/env/`. Anchoring to `/env/` ignores only a root-level virtual environment directory while keeping `src/env/` tracked in Git.

## ADR-008: Phase 1.5 Pluggable Evaluator Hook, Exact Snapshot Restoration, and Thread-Safe App Factory
- **Phase:** Phase 1.5 (Live Web Debugger)
- **Decision:**
  1. Introduce `ModelEvaluator(Protocol)`, `SolverEvaluator`, and a `load_checkpoint_evaluator(checkpoint_path)` stub raising `NotImplementedError` (or `FileNotFoundError`) so Phase 4 can drop in PyTorch `.pt` loading without touching session or API routes and Phase 1.5 keeps `torch` unimported.
  2. Store immutable `GameSnapshot` deep copies (including `env_rng_state`) and explicitly call `env._compute_neighbor_counts()` whenever restoring a snapshot with `mines_placed=True` during `undo()` or `find_loss()`.
  3. Expose `create_app(checkpoints_dir=...)` guarded by a `threading.Lock` around `GameSession` mutations, mapping `ValueError`/`FileNotFoundError`/`NotImplementedError` to HTTP `400`/`404`/`501`.
  4. Ignore `graphify-out/` in `.gitignore` to keep local AST knowledge-graph outputs untracked.
- **Rationale:** `MinesweeperEnv` caches neighbor mine counts in `_neighbor_counts` rather than recomputing them on each `step()`, so restoring `board` and `mines` without recomputing `_neighbor_counts` would corrupt clues and BFS cascades after Undo or Find-Loss. A `create_app` factory enables isolated `TestClient` tests with temporary `checkpoints/` folders while preserving `uvicorn src.web.server:app`, and a `threading.Lock` prevents concurrent UI requests from racing on `GameSession`.
- **Alternatives Considered:** Rebuilding `MinesweeperEnv` from action replay on every undo (rejected: slower and fails if RNG state diverges); global module-only app state without a factory (rejected: couples tests to the repo's `checkpoints/` folder).

## ADR-009: Vectorized $D_4$ Batch Encoding, All-Masked Target Guard, Atomic Checkpoints, and Subprocess Import Tests
- **Phase:** Phase 2 (FCN & Masked Double DQN Core)
- **Decision:**
  1. Implement `encode_boards_batch` directly over `(B, H, W)` NumPy batches and apply $D_4$ dihedral transforms in vectorized symmetry-index buckets (`sym_ids` over 8 transforms for square boards, 4 for rectangular boards) rather than looping per transition.
  2. Guard `DDQNAgent.compute_targets` with `(1.0 - dones) * next_masks.any(dim=1)` so terminal or zero-valid-tile next states never bootstrap `-1e9` masked values, and write `.pt` checkpoints atomically via a `.tmp` file + `os.replace`.
  3. Run the `torch`-free import isolation assertions in `tests/test_env.py` and `tests/test_web.py` inside clean Python subprocesses (`subprocess.run([sys.executable, "-c", ...])`) instead of checking `sys.modules` in the shared pytest process.
- **Rationale:** Bucketed $D_4$ + vectorized batch encoding keeps `ReplayBuffer.sample(128)` fast on CPU while staying bit-for-bit identical to `encode_board()`. Guarding all-masked `next_masks` prevents `-1e9` leakage if a caller passes a terminal/full-board transition with `done=False`, and atomic `.pt` replacement protects Phase 4 live hot-reloading from partial reads. Finally, running `pytest tests/` in one process imports `torch` during `tests/test_agent.py` collection, which previously polluted `sys.modules` for Phase 1/1.5 isolation checks; subprocess checks preserve the strict decoupling invariant truthfully.
- **Alternatives Considered:** Per-sample Python loops calling `encode_board()` (rejected: ~10–20× slower for batch size 128); skipping `sys.modules` `torch` checks once PyTorch is installed (rejected: weakens regression protection for keeping `src/env/` and Phase 1.5 `src/web/` PyTorch-free).

## ADR-010: Headless Training Loop Final-Episode Eval, Scheduler Resume Serialization, CLI Directory Overrides & Colab Notebook
- **Phase:** Phase 3 (Headless Training Loop, Dual Logging & Smoke Test)
- **Decision:**
  1. Trigger deterministic `evaluate_agent` + CSV/TensorBoard logging both every `eval_every` episodes **and** unconditionally on the final target episode (`episode == target_episodes`), defaulting `train_loss` and `mean_q` to `0.0` when evaluation occurs before `max(min_buffer_size, batch_size)` warmup transitions are collected.
  2. Persist `scheduler_state_dict` (`ReduceLROnPlateau` without deprecated `verbose`) and `run_name` / `elapsed_sec` inside checkpoint `metadata`, and append to `logs/<run_name>.csv` without rewriting the header when resuming an existing CSV.
  3. Expose optional `--eval-every`, `--eval-games`, `--checkpoint-every`, `--checkpoint-dir`, `--log-dir`, and `--tb-dir` CLI overrides in `src/train.py`, and pair them with `notebooks/train_colab.ipynb` for Google Drive-backed Colab GPU (`T4`/`L4`/`A100`) training.
- **Rationale:** Short runs such as the 200-episode `6×6` smoke test (`eval_every: 500`, `min_buffer_size: 1000`) would otherwise finish with zero CSV rows, zero `best_6x6.pt` saves, or undefined loss/Q averages. Saving `ReduceLROnPlateau` state in `metadata` keeps `best` / `patience` tracking intact across `--resume` without breaking Phase 2's checkpoint schema (`DDQNAgent.save_checkpoint`). Directory CLI overrides let Colab write directly to `/content/drive/MyDrive/minesweeper_rl/` without mutating tracked YAML files, and avoiding `pip install torch` in Colab preserves its preinstalled CUDA PyTorch runtime.
- **Alternatives Considered:** Lowering `eval_every` or `min_buffer_size` in `configs/board_6x6.yaml` (rejected: preserves full GPU-scale config defaults per ADR-002); modifying `DDQNAgent.save_checkpoint` schema with a new top-level key (rejected: storing `scheduler_state_dict` in `metadata` keeps Phase 2 checkpoint contracts unchanged).

## ADR-011: Lazy PyTorch Loading, `(path, mtime_ns, size)` Hot-Reload Caching, and Single-Entry Board Inference Cache
- **Phase:** Phase 4 (Checkpoint Debugger Integration & Zero-Shot Transfer)
- **Decision:**
  1. Import `torch` and `src.agent.*` lazily inside `load_checkpoint_evaluator` / `CheckpointEvaluator._predict_q_2d` in `src/web/game_session.py` and inside `load_checkpoint_agent` / `CheckpointAgentFn.__call__` in `src/evaluate.py`, keeping module-level imports 100% `torch`-free.
  2. Cache loaded CPU `CheckpointEvaluator` instances in a thread-safe dict keyed by resolved `Path` storing `(mtime_ns, file_size, evaluator)`, and invoke `GameSession._refresh_evaluator_if_needed()` once at the entry of `step_ai`, `step_human`, and `find_loss`.
  3. Cache the single most recent `(board.shape, board.tobytes())` Q-value grid inside `CheckpointEvaluator`, map corrupt/incompatible `.pt` files to `ValueError` (HTTP `400`), and support both `--zero-shot-suite` (comparison table against `heuristic` and `random`) and `--boards` (single-agent multi-board table) in `src/evaluate.py`.
- **Rationale:**
  - Lazy imports preserve the Phase 1/1.5 `torch`-free import isolation invariants (`test_torch_not_imported_in_phase_1` and `test_torch_not_imported_in_phase_1_5`) and avoid PyTorch startup cost for baseline-only runs.
  - Keying the cache by resolved `Path` and comparing `(mtime_ns, file_size)` replaces stale entries in-place when `best_9x9.pt` is overwritten during live training (avoiding unbounded cache growth and coarse timestamp collisions).
  - `step_ai` and `find_loss` call `score_actions` immediately followed by `select_action` on the identical board; a single-entry board-bytes cache cuts CPU forward passes in half with zero stale-state risk.
- **Alternatives Considered:** Top-level `import torch` in `game_session.py` and `evaluate.py` (rejected: breaks Phase 1/1.5 import isolation); keying cache by `(path, mtime)` tuple as dictionary key (rejected: retains old models in memory across repeated training overwrites); returning HTTP `500`/`501` on corrupt `.pt` files (rejected: HTTP `400` cleanly signals invalid checkpoint input).

## ADR-012: $\epsilon$-Gated Plateau / Cosine LR Scheduling, Fine-Tuning `--resume` with Buffer Warm-Up, and 500-Game Fixed-Seed Eval
- **Phase:** Post-Phase-3 Fine-Tuning & Scheduling Stabilization
- **Decision:**
  1. Standardize periodic training evaluation on `eval_games=500` with fixed `eval_seed=42` (`1,000` default for standalone `src.evaluate` CLI runs), and accelerate `epsilon` decay (`eps_decay_episodes=8000` on `6×6`, `35000` on `9×9`).
  2. Gate `ReduceLROnPlateau` (`lr_gate_on_eps_floor=True`) so LR cannot step down before replay buffer warm-up completes and `epsilon` reaches `eps_end`, and add a monotonic `CosineAnnealingLR` option (`lr_schedule: cosine`) bounded by `T_max` so LR never rebounds.
  3. Add `--finetune` alongside `--resume` (plus CLI overrides `--lr`, `--lr-min`, `--lr-schedule`, `--eps-start`, `--eps-end`, `--eps-decay-episodes`, `--min-buffer-size`/`--warmup-steps`, `--extra-episodes`) and `configs/finetune_9x9.yaml` (`120k` additional episodes, `15,000`-step buffer warm-up, $\epsilon: 0.015 \to 0.01$, cosine LR `1e-4 -> 3e-5`), keeping `in_channels=11`.
- **Rationale:** In the initial `100k`-episode `9×9` Colab run, `ReduceLROnPlateau` hit `lr_min=1e-4` by episode `40k` while $\epsilon \approx 0.47$, starving low-$\epsilon$ policy refinement until $\epsilon$ reached `0.01` at `75k`, while `200`-game eval introduced `±4–5%` binomial noise. Gating LR on `eps_end` (or using monotonic cosine annealing during fine-tuning) keeps high-LR exploration separate from low-LR greedy polishing; preserving online + target + Adam curvature state while resetting LR/scheduler and warming up a fresh `15k`-step replay buffer avoids catastrophic forgetting or early-batch correlation; and retaining `11` input channels preserves compatibility with the `100k` weights before testing any 12th mine-density channel.
- **Alternatives Considered:** Unconditionally stepping `ReduceLROnPlateau` from episode 1 (rejected: premature LR collapse under exploration noise); switching immediately to 12 input channels with global mine density (rejected: breaks direct fine-tuning from the `100k` checkpoint and is deferred to a separate from-scratch experiment if `/api/find-loss` shows endgame mine-counting errors).

## ADR-013: 500k `int8` Buffer, EMA Evaluation Weights (`ema_decay=0.999`), O(1) Mine-Hit Oversampling, and Peak Checkpoint Protection
- **Phase:** Stage 4 Post-Fine-Tuning Stabilization
- **Decision:**
  1. Add O(1) swap-remove tracking of terminal mine-hit transitions (`done and reward <= -0.5`) in `ReplayBuffer` with `sample(..., mine_sample_ratio=0.15)` and expand Stage 4 buffer capacity to `500,000` (`configs/polish_9x9.yaml`).
  2. Add optional `ema_net` (`ema_decay=0.999`) to `DDQNAgent` updated after every optimizer step, evaluate greedy policies using `ema_net`, and save EMA weights into `best_<H>x<W>.pt` and `<run_name>_best.pt` strictly on improved 500-game fixed-seed eval win rate (leaving `online_net` + `ema_state_dict` in `_latest.pt`).
  3. Lower Stage 4 LR to `3e-5 -> 5e-6` (`cosine`), raise the exploration floor to `0.04 -> 0.03`, and add Colab Cells 14–17 (including `best_9x9_peak_backup.pt` protection and 1,000-game verification).
- **Rationale:** During `finetune_9x9`, the agent peaked at **`87.6%`** around episode `215k` (`best_9x9.pt`) before oscillating down toward `~80%` by episode `220k`: `lr=1e-4` and a `100k` buffer with `epsilon=0.01` allowed lethal edge-case patterns to age out of the replay buffer and caused late-stage argmax flips. Expanding the `int8` buffer to `500k` (~40 MB RAM), keeping `15%` mine-hit oversampling + `0.03` exploration, lowering LR to `3e-5 -> 5e-6`, and evaluating with `0.999` EMA weights directly stabilizes Q-estimates near `-1.0` without changing the 11-channel FCN architecture.
- **Alternatives Considered:** Full Proportional Prioritized Experience Replay with SumTree (rejected: higher memory/CPU overhead and extra importance-sampling hyperparameters vs. zero-cost O(1) mine-slot indexing); lowering `epsilon` further to `0.005` (rejected: starves the buffer of fresh lethal boundary examples).

## ADR-014: `16×16` → `16×30` Curriculum Training, `float32`-Guarded CUDA AMP, and `train_every=4`
- **Phase:** Stage 5 Large-Board (`16×16` → `16×30`) Curriculum
- **Decision:**
  1. Add a two-stage curriculum (`configs/board_16x16.yaml` and `configs/board_16x30.yaml`) warm-starting via `--init-from` from `polish_9x9_best.pt` → `best_16x16.pt` → `best_16x30.pt`, retaining `in_channels=11`, `buffer_size=500_000`, `ema_decay=0.999`, and `mine_sample_ratio=0.15`.
  2. Set `train_every=4` (`--train-every`) and enable safe CUDA mixed precision (`use_amp=True`, `--amp`/`--no-amp`), running only `MinesweeperFCN` forward passes under `bfloat16`/`float16` autocast while casting outputs to `float32` before `-1e9` action masking, Bellman target computation, and `SmoothL1Loss`.
  3. Set periodic `eval_games=200` on `16×16`/`16×30` during training, reserving `500–1,000` games for post-training verification (`Cell 21`).
- **Rationale:** Zero-shot evaluation of the `95%`-accurate `9×9` policy hit `52%` on `16×16` (`15.6%` density) and `0%` on `16×30` (`20.6%` density) because `9×9` never exposes interior padding-free tiles or high-density `4–6` clues. Stepping through `16×16` before `16×30` smoothly bridges density and border-padding shifts without losing weight compatibility. Meanwhile, `16×30` (`480` cells) is ~6× more compute-intensive per batch than `9×9`; `train_every=4` + CUDA AMP delivers ~8× wall-clock speedup while `float32` masking prevents `-1e9` overflow in `float16`.
- **Alternatives Considered:** Training `16×30` directly from scratch with a deeper network or 12th mine-density channel (rejected as first step: discards the converged `9×9` deduction backbone and requires much longer early exploration); running `SmoothL1Loss` and `-1e9` masking in raw `float16` (rejected: `-1e9` overflows `float16` range `[-65504, 65504]`).

## ADR-015: Batched $D_4$ Test-Time Augmentation (TTA) and v2 Residual FCN with 12th Global Mine-Density Channel
- **Phase:** v2 Architecture & Inference Optimization
- **Decision:**
  1. Add batched $D_4$ Test-Time Augmentation (`tta=True` in `DDQNAgent.predict_q_values`/`select_action` and `--tta` in `src/evaluate.py`), running all shape-preserving symmetries (`8` on square, `4` on rectangular) in a single batched forward pass and averaging inverted Q-maps before `argmax`.
  2. Add an opt-in 12th global mine-density channel (`clip(num_mines / max(1, unrevealed), 0, 1)`, zero hidden-state leakage, zero extra `int8` replay buffer RAM) across `MinesweeperEnv`, `encode_board`, `ReplayBuffer`, `src/train.py`, `src/evaluate.py`, and `CheckpointEvaluator`.
  3. Add `MinesweeperResNetFCN` (`arch="resnet"`, `8` `ResidualBlock`s = `17` conv layers, `35×35` RF, no pooling/BatchNorm), `configs/v2_resnet_{9x9,16x16,16x30}.yaml` (`gamma: 0.30–0.35`), and a dedicated `notebooks/train_v2_colab.ipynb` using isolated Drive storage (`/content/drive/MyDrive/minesweeper_rl_v2`).
- **Rationale:** v1 `best_16x30.pt` reached `100%` (50/50) on `9×9`, `76%` on `16×16`, and `21%` peak on `16×30`, but its `11×11` receptive field and 11-channel input cannot propagate constraint chains >5 tiles or observe board-wide mine density. TTA yields an immediate zero-retraining stability boost on v1, while v2's `35×35` ResNet + 12th density channel + higher $\gamma$ targets Expert `16×30` ceilings without breaking any v1 checkpoints or tests.
- **Alternatives Considered:** Adding BatchNorm to `ResidualBlock` (rejected: non-stationary batch stats destabilize bootstrapped Q-targets); overwriting v1 checkpoints in the same Drive directory (rejected: isolated `minesweeper_rl_v2` preserves all v1 artifacts).

## ADR-016: v3 Multi-Size Dense Bayesian Safety Self-Play (`MinesweeperGNResNet`)
- **Phase:** v3 Universal Neural Solver (`src/train_v3.py`)
- **Decision:** Replace sparse single-tile DDQN TD-bootstrapping with dense per-cell weighted Binary Cross-Entropy (`frontier_weight=1.0`, `interior_weight=0.15`) predicting calibrated safety probabilities $\sigma(\text{logit}) = P(\text{safe} \mid \text{obs})$ simultaneously across canonical (`9×9`, `16×16`, `16×30`) and domain-randomized board buckets using `MinesweeperGNResNet` (`GroupNorm(8)` + `SiLU` + zero-init residual tail + KataGo-style spatial mean global context on odd blocks, `1.82M` params).
- **Rationale:** Empirical `v2` logs proved that even a `35×35` RF 12-channel ResNet under DDQN suffered Q-overestimation on `9×9` (`mean_q: -0.27 → +0.21`) and stalled at `1–5%` on `16×30` due to sparse 1-tile credit assignment. Supervising all unrevealed cells simultaneously with strictly proper observation-dependent weights preserves exact Bayesian calibration with zero inference leakage, doubling Expert `16×30` win rate (`21% → 45.0%` with TTA, `90.6%` safe cleared) in 34 minutes.
- **Alternatives Considered:** Continuing to tune DDQN reward shaping and $\gamma$ on `16×30` (rejected: fundamentally limited to 1 TD target per ~470 unrevealed tiles).

## ADR-017: v3.1 True Scale-Invariant `MinesweeperLNResNet` & v4 `GNResNet-XL` Scaling Study
- **Phase:** v3.1 & v4 Generalization and Scaling Experiments
- **Decision:**
  1. Add `MinesweeperLNResNet` (`arch="ln_resnet"`) replacing `GroupNorm` with per-pixel `LayerNorm2d` (zero `(H, W)` spatial coupling) and restricting global context pooling to the visible frontier mask (`ch 10`), paired with 6-bucket multi-random training and unseen `24×24` (`115` mines) evaluation.
  2. Test a 3× parameter scale-up (`v4_gn_resnet_xl.yaml`: `C=192`, `L=8`, `35×35` RF, `5.43M` params, `2×` buffer, batch `96`, 80k steps).
- **Rationale:** `LNResNet` proved tightly reproducible across two independent 60k runs (`68.05` and `68.38` 5-board composite; project-high **46.5%** Expert peak) while remaining mathematically invariant to blank board area. Meanwhile, `v4-XL` achieved the top 5-board composite (`69.57`) and strong `24×24` transfer (`53.3%`, peak `56.0%`), but plateaued at `45.3%` on `16×30` — establishing that network capacity is no longer the Expert bottleneck.
- **Alternatives Considered:** Scaling further to >15M parameters (rejected: diminishing returns on Expert `16×30` relative to inference cost).

## ADR-018: v5 Dual-Head Gated Win-Probability Tie-Breaker & Calibration-Drift Fix
- **Phase:** v5 Forced-Guess Optimization & Calibration Stabilization
- **Decision:**
  1. Add optional `dual_head=True` to `MinesweeperGNResNet`/`MinesweeperLNResNet` with a zero-initialized Monte Carlo `win_head` trained on completed episode outcomes (`win_loss_weight=0.25`) with joint $D_4$ board+action augmentation, plus gated inference (`combine_safety_and_win_scores`: bypasses `win_head` whenever $\max P(\text{safe}) \ge 0.99$, activates $\log P(\text{safe}) + \alpha \log P(\text{win})$ only during forced guesses).
  2. Raise `eps_end` from `0.02 → 0.05` and add temperature-scaled softmax rollout sampling (`rollout_temp=0.35`) to prevent late-stage `frontier_bce` drift.
- **Rationale:** Training `v5` from scratch (`v5_dual_head_universal.yaml`) matched 5.43M-param `v4` on the 5-board composite (`69.25` vs `69.57`) at 3× smaller size (`1.83M`), hit `90.3%` safe cleared on `16×30` without TTA and `84.5%` on unseen `12×20`, and stabilized late-stage `FBCE` (`0.1116` at step 60k). Remaining losses on `16×30` confirm that breaking past ~46% requires hybridizing with an exact coupled-subset CSP solver rather than pure neural forward passes.
- **Alternatives Considered:** Always blending `win_head` into every move (rejected: risks overriding 99.9% logical deductions on deterministic cells).

---

## Template for New Decisions

```markdown
## ADR-XXX: <Short Title>
- **Phase:** Phase <N>
- **Decision:** <What was decided>
- **Rationale:** <Why this choice was made>
- **Alternatives Considered:** <Other options and why they were not chosen>
```
