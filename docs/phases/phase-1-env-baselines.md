# Phase 1 — Headless Environment, Baselines & Evaluation Harness

**Prerequisites:** Phase 0 complete (`SPEC.md`, `pyproject.toml`).  
**Reference:** See [SPEC.md](../../SPEC.md) for overall architecture. Do **not** install or import PyTorch in this phase.

---

## Objective
Implement the deterministic, fast, Gymnasium-compliant `MinesweeperEnv`, rule-based baseline solvers (`RandomValidSolver`, `SinglePointSolver`), YAML board configurations, fixed-seed evaluation script, and comprehensive unit tests.

---

## Environment Setup (if `.venv` does not exist yet)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

---

## Files to Create

### 1. `configs/board_6x6.yaml` & `configs/board_9x9.yaml`
Store board geometry, full DDQN hyperparameters (`hidden_channels: 128`, `batch_size: 128`, `buffer_size: 100000`, `gamma: 0.15`, `lr: 1e-3`, `lr_min: 1e-4`, `tau: 0.005`, `eps_start: 1.0`, `eps_end: 0.01`, `grad_clip: 1.0`), evaluation frequency, checkpoint frequency, and logging toggles (`csv: true`, `tensorboard: true`).
- `board_6x6.yaml`: `rows: 6, cols: 6, num_mines: 5`, target smoke-test episodes (e.g. `20000`).
- `board_9x9.yaml`: `rows: 9, cols: 9, num_mines: 10`, main benchmark episodes (e.g. `100000`).

### 2. `src/env/__init__.py` & `src/env/minesweeper_env.py`
Implement `MinesweeperEnv(gymnasium.Env)` with:
- **Constructor:** `MinesweeperEnv(rows: int = 9, cols: int = 9, num_mines: int = 10, render_mode: str | None = None)`
  - Validate `rows >= 2`, `cols >= 2`, `1 <= num_mines < rows * cols`.
- **Spaces:**
  - `observation_space = spaces.Box(low=0.0, high=1.0, shape=(11, rows, cols), dtype=np.float32)`
  - `action_space = spaces.Discrete(rows * cols)` where action `a` maps to `(a // cols, a % cols)`.
- **Internal State:**
  - `self.board`: `np.ndarray` of shape `(H, W)`, dtype `np.int8` (`-1` = hidden, `0..8` = revealed clue).
  - `self.mines`: `np.ndarray` of shape `(H, W)`, dtype `np.bool_` (all `False` until first click).
  - `self.mines_placed: bool`, `self.step_count: int`, `self.status: str` (`"playing" | "won" | "lost"`).
  - Export a helper function `encode_board(board: np.ndarray) -> np.ndarray` (pure NumPy, reusable by `ReplayBuffer` in Phase 2!) that returns a **fresh** `(11, H, W)` `np.float32` array:
    - Channel `0`: `board == -1` (hidden mask)
    - Channels `1..9`: one-hot `board == 0` through `board == 8`
    - Channel `10`: frontier mask — hidden cells (`board == -1`) that have at least one 8-connected revealed neighbor (`board >= 0`).
- **First-Click 3×3 Safe Zone:**
  - On Move 1 (`not self.mines_placed`), place `num_mines` uniformly without replacement using `self.np_random` excluding the 3×3 neighborhood centered on `(r, c)`.
  - Edge case: if `H * W - len(safe_3x3) < num_mines`, gracefully fall back to excluding only `(r, c)`.
- **BFS Zero-Cascade:**
  - Iterative `collections.deque` flood-fill when a revealed cell has neighbor mine count `0`, uncovering all contiguous `0`s and their numbered boundary cells.
- **Confirmed Reward Structure:**
  - **Win** (all `H * W - num_mines` safe cells uncovered): `+1.0`, `terminated = True`
  - **Mine Hit**: `-1.0`, `terminated = True`
  - **Move 1** (first click, if not an immediate win): `0.0`
  - **Subsequent Frontier Click** (clicked cell was in the frontier before reveal): `+0.3` (flat per step, regardless of how many cells BFS uncovers)
  - **Subsequent Blind Guess** (clicked cell had 0 revealed neighbors before reveal, after Move 1): `-0.3`
  - **Invalid / Already-Revealed Click Guard:** If `action` targets an already-revealed tile, do not mutate board, return reward `0.0`, `terminated = False`, `info["invalid_action"] = True` (satisfies `check_env` random action sampling safely).
- **`info` dict on `reset()` and `step()`:**
  - `"action_mask"`: fresh `np.ndarray` of shape `(H * W,)`, dtype `np.int8` (`1` = hidden, `0` = revealed)
  - `"board"`: copy of `self.board` (`int8`)
  - `"status"`: `"playing" | "won" | "lost"`
  - `"safe_cleared"`: `int`
  - `"safe_total"`: `int` (`H * W - num_mines`)
  - `"was_frontier"`: `bool` (on `step()`)

### 3. `src/env/solvers.py`
Implement a clean base protocol / interface plus two baselines:
- `RandomValidSolver`: Uniformly samples from indices where `action_mask == 1`.
- `SinglePointSolver`:
  - Iterates over revealed clues (`1..8`).
  - Tracks inferred mine set: if `len(hidden_neighbors) == clue`, mark all those hidden neighbors as inferred mines.
  - Finds guaranteed safe cells: if `len(inferred_mine_neighbors) == clue`, any other hidden neighbor is guaranteed safe.
  - Iterates to a fixed point, then picks a guaranteed safe cell if available; otherwise falls back to a random frontier cell (if any), else a random valid cell.
  - Also expose `score_actions(board, action_mask)` returning a `(H, W)` array of `float | None` (e.g., `+1.0` guaranteed safe, `-1.0` guaranteed mine, `0.2` frontier fallback, `0.0` blind fallback, `None` for revealed) so Phase 1.5's web debugger can render heatmap/Top-3 previews even before PyTorch exists.

### 4. `src/evaluate.py`
- CLI: `python -m src.evaluate --agent random|heuristic --board 6x6|9x9|16x16|16x30 --games 500 --seed 42`
- Also export `evaluate_agent(agent_fn, rows, cols, num_mines, num_games=500, seed=42) -> dict` for reuse in `train.py` (Phase 3) and `.pt` eval (Phase 4).
- Metrics reported:
  - `win_rate` (%)
  - `mean_safe_cleared_pct` (%)
  - `frontier_click_ratio` (%) (for moves after Move 1)
  - `steps_per_sec`

### 5. `tests/test_env.py`
Verify:
- Corner, edge, and interior neighbor counts.
- First-click 3×3 safe zone across 100 random seeds + fallback when `H * W - 9 < num_mines`.
- Iterative BFS zero-cascade completeness on controlled mine layouts.
- All reward cases: Move 1 `0.0`, immediate win `+1.0`, frontier `+0.3` (flat even on flood fill), blind guess `-0.3`, mine hit `-1.0`.
- Observation shape `(11, H, W)`, dtype `float32`, distinct copy immutability, frontier channel accuracy.
- `action_mask` matches `(board == -1).reshape(-1)` at every step.
- `gymnasium.utils.env_checker.check_env(MinesweeperEnv(6, 6, 5), skip_render_check=True)` passes with zero errors.
- `SinglePointSolver` achieves significantly higher win rate than `RandomValidSolver` on `6×6` (5 mines).

---

## Verification & Exit Gate

Run these commands and confirm all pass:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_env.py -v
.\.venv\Scripts\python.exe -m src.evaluate --agent random --board 6x6 --games 200
.\.venv\Scripts\python.exe -m src.evaluate --agent heuristic --board 6x6 --games 200
.\.venv\Scripts\python.exe -m src.evaluate --agent heuristic --board 9x9 --games 200
```

**Before finishing this phase:**
1. Update the status table in `docs/README.md` (`Phase 1` → `[x]`).
2. Commit and push to `origin main`.
