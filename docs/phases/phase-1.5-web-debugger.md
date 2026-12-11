# Phase 1.5 — Minimal Live Web Debugger (Win95 Retro UI + Baselines)

**Prerequisites:** Phase 1 complete (`MinesweeperEnv`, `solvers.py`, `tests/test_env.py` passing).  
**Required Reading:** [SPEC.md](../../SPEC.md) Section 4.3, [ARCHITECTURE.md](../ARCHITECTURE.md), and [DECISION_PROCESS.md](../DECISION_PROCESS.md). Do **not** require PyTorch yet (leave a clean hook for `.pt` checkpoint loading in Phase 4).

---

## Objective
Stand up the decoupled FastAPI server (`http://localhost:8000`) and zero-build vanilla HTML/CSS/JS frontend styled in **classic Windows 95 Minesweeper aesthetics**, wired to the `random` and `heuristic` baselines so flood-fill, action masking, undo, X-Ray, and Find Next Loss can be visually verified early.

---

## Files to Create

### 1. `src/web/__init__.py` & `src/web/game_session.py`
Implement `GameSession`:
- Holds the active `MinesweeperEnv`, active model/solver name (`"random"`, `"heuristic"`, or future `.pt` path), RNG seed, and an **immutable snapshot history stack** (`list[GameSnapshot]`) storing deep copies of `(board, mines, mines_placed, step_count, status, reward, last_action)` so `/api/history/undo` restores exact state (even undoing a mine hit!).
- Pluggable evaluator interface so Phase 4 can drop in a PyTorch `.pt` loader without rewriting session or API logic.
- Computes `q_values` (2D list of `float | None`, `None` for revealed cells) and `top_k` (top 3 valid actions sorted descending by score) from the active solver/model on every state.
- `find_loss(max_episodes: int = 200)`:
  - Runs up to `max_episodes` silent games using the active solver/model.
  - On the first episode that ends in a mine hit, restores the session history up to **1 move before the fatal click** and sets `fatal_action = {"row": r, "col": c, "q_value": q}`.
  - If all `max_episodes` are won, leaves session cleanly intact and returns `found_loss: false`.
- `get_state_payload()` returns the unified JSON schema:
  ```json
  {
    "rows": 9,
    "cols": 9,
    "mines_total": 10,
    "step": 14,
    "status": "playing",
    "reward": 0.3,
    "model": "heuristic",
    "board": [[-1, 1, 0]],
    "mines": [[1, 0, 0]],
    "q_values": [[0.2, null, null]],
    "action_mask": [[1, 0, 0]],
    "last_action": {"row": 3, "col": 4, "q_value": 1.0},
    "fatal_action": null,
    "top_k": [
      {"row": 2, "col": 5, "q_value": 1.0},
      {"row": 4, "col": 4, "q_value": 0.2},
      {"row": 1, "col": 6, "q_value": 0.2}
    ],
    "metrics": {"safe_cleared": 38, "safe_total": 71},
    "can_undo": true
  }
  ```

### 2. `src/web/server.py`
FastAPI app exposing:
- `GET /` → serves `src/web/static/index.html`
- Static mount `/static` → `src/web/static/`
- `GET /api/checkpoints` → returns `{"models": ["heuristic", "random", ...sorted .pt files in checkpoints/]}`
- `POST /api/new-game` → body `{rows?: int, cols?: int, mines?: int, seed?: int | null, model_path?: str}`
- `POST /api/step/ai` → optional `{epsilon?: float}`; runs one AI/baseline step
- `POST /api/step/human` → body `{row: int, col: int}`; steps env manually & recomputes hints/Q-values
- `POST /api/history/undo` → pops last snapshot from stack
- `POST /api/find-loss` → optional `{max_episodes?: int}` (default `200`); returns pre-fatal state with `fatal_action` and `episodes_searched`

### 3. `src/web/static/index.html`, `style.css`, `app.js`
Zero-build vanilla HTML5 / CSS3 Grid / ES6 JS implementing:
- **Classic Windows 95 Retro Theme:**
  - Silver/gray beveled 3D window frame (`#c0c0c0`, light `#ffffff`, shadow `#808080`, dark `#404040`).
  - Top bar with red 7-segment LED counters (remaining mines minus visual flags; step count) and clickable classic smiley reset button (`🙂` playing, `😎` won, `😵` lost).
  - Traditional Minesweeper clue colors (`1`=`#0000ff`, `2`=`#008000`, `3`=`#ff0000`, `4`=`#000080`, `5`=`#800000`, `6`=`#008080`, `7`=`#000000`, `8`=`#808080`).
- **Debugger Controls & HUD:**
  - Model selector dropdown (refreshed from `/api/checkpoints`)
  - Board preset buttons/dropdown (`6×6 / 5`, `9×9 / 10`, `16×16 / 40`, `16×30 / 99`) + optional seed input
  - Play / Pause toggle + Speed slider (`1–20` moves/sec)
  - Step Forward (`→`), Undo (`←`), New Game (`N`), Find Next Loss (`L`)
  - Toggles: **Q-Value Heatmap (`H`)**, **X-Ray Mines (`X`)**, **Top-3 Badges**
  - Diagnostic HUD panel showing step, last reward, safe tiles cleared (`X / Y`), Top-3 candidate table, and fatal-click callout when triggered by Find Next Loss.
- **Interactive Board Features:**
  - Left-click on hidden tile → `POST /api/step/human` (also clears any client-side flag on that tile).
  - Right-click (`contextmenu`) on hidden tile → toggles client-side visual flag `🚩` (pure human QoL, never sent to backend/RL).
  - Hover tooltip on hidden tiles showing `(row, col)` and exact `Q-value` (or baseline score).
  - Fatal tile highlight ring when `fatal_action` is present.
- **Keyboard Shortcuts:**
  - `Space`: Play / Pause auto-play
  - `ArrowRight`: Step Forward (AI)
  - `ArrowLeft`: Undo
  - `X`: Toggle X-Ray
  - `H`: Toggle Q-Value Heatmap
  - `L`: Find Next Loss
  - `N`: New Game
  - *(Ignore shortcuts when focus is inside an `<input>` or `<select>`.)*

### 4. `tests/test_web.py`
Using `fastapi.testclient.TestClient`:
- Verify `GET /` returns `200` HTML and `GET /api/checkpoints` includes `random` and `heuristic`.
- Verify `POST /api/new-game` initializes requested board size (`6×6`, `9×9`, `16×16`).
- Verify `POST /api/step/ai`, `POST /api/step/human`, and `POST /api/history/undo` preserve exact board/step state.
- Verify `POST /api/find-loss` with `random` finds a loss, sets `status == "playing"` (1 move before the fatal click), populates `fatal_action`, and stepping onto `fatal_action` hits a mine (`status == "lost"`).

---

## Verification & Exit Gate

1. Automated tests:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/test_env.py tests/test_web.py -v
   ```
2. Manual/Browser verification:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn src.web.server:app --port 8000
   ```
   Open `http://localhost:8000` and verify Win95 styling, Play/Pause, Undo, right-click flags, X-Ray, Heatmap, Find Next Loss, and keyboard shortcuts.

**Before finishing this phase (mandatory exit gate):**
1. Update [docs/ARCHITECTURE.md](../ARCHITECTURE.md) with the implemented `src/web/` modules, REST endpoints, and frontend structure.
2. Record any non-trivial implementation decisions or trade-offs as a new ADR in [docs/DECISION_PROCESS.md](../DECISION_PROCESS.md).
3. Update the status table in [docs/README.md](../README.md) (`Phase 1.5` → `[x]`).
4. Commit and push to `origin main`.
