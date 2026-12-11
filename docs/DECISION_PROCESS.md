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

---

## Template for New Decisions

```markdown
## ADR-XXX: <Short Title>
- **Phase:** Phase <N>
- **Decision:** <What was decided>
- **Rationale:** <Why this choice was made>
- **Alternatives Considered:** <Other options and why they were not chosen>
```
