# Phase 4 — Checkpoint Debugger Integration & Zero-Shot Transfer

**Prerequisites:** Phase 1.5, Phase 2, and Phase 3 complete (at least one smoke `.pt` checkpoint in `checkpoints/`).  
**Required Reading:** [SPEC.md](../../SPEC.md) Sections 4.3 and 5, [ARCHITECTURE.md](../ARCHITECTURE.md), and [DECISION_PROCESS.md](../DECISION_PROCESS.md).

---

## Objective
Wire saved `.pt` checkpoints into both the **FastAPI Win95 Live Web Debugger** (`torch.no_grad()`, `map_location="cpu"`) and **`src/evaluate.py`** so you can hot-swap models, inspect live Q-value heatmaps and Top-3 predictions, diagnose mine-hit failures with Find Next Loss, and benchmark zero-shot transfer on `16×16` (40 mines) and `16×30` (99 mines).

---

## Files to Modify

### 1. `src/web/game_session.py`
- Implement `.pt` checkpoint loader using `MinesweeperFCN` under `torch.no_grad()` on CPU (`map_location="cpu"`).
- Cache the loaded model by `(path, mtime)` so hot-swapping checkpoints or re-saving `best_9x9.pt` during training automatically reloads updated weights without restarting the server.
- Compute true per-tile Q-values for all hidden cells (`action_mask == 1`), `null` for revealed cells, and exact `top_k` (Top 3 highest-Q valid moves).
- Ensure arbitrary board sizes (`6×6`, `9×9`, `16×16`, `16×30`) work seamlessly with any `.pt` checkpoint (board-size-invariant FCN).

### 2. `src/evaluate.py`
- Support `--agent checkpoints/<file>.pt` (auto-detects `.pt` path, loads `MinesweeperFCN` on `cuda` or `cpu` under `torch.no_grad()`).
- Add a convenience `--zero-shot-suite` flag to evaluate a single `.pt` checkpoint sequentially across `6×6` (5 mines), `9×9` (10 mines), `16×16` (40 mines), and `16×30` (99 mines) and print a formatted comparison table against `random` and `heuristic`.

### 3. `src/web/static/app.js` & `style.css` (polish if needed)
- Verify heatmap color scaling adapts cleanly to real continuous Q-values (e.g., min-max normalization across currently valid hidden tiles, with clear red → yellow → green contrast over beveled Win95 tiles).
- Verify hover tooltips show exact Q-value to 3 decimal places and rank (`#1`, `#2`, `#3`) if in Top-3.

### 4. `tests/test_web.py` & `tests/test_agent.py`
- Add a test saving a temporary `.pt` checkpoint and verifying:
  - `GET /api/checkpoints` discovers it.
  - `POST /api/new-game` with `model_path` loads it and returns valid continuous `q_values` and `top_k`.
  - Live resizing to `16×16` and `16×30` with the same `6×6`-trained checkpoint succeeds with valid Q-values.
  - `POST /api/find-loss` works with a `.pt` checkpoint and stops 1 move before the fatal click.

---

## Verification & Exit Gate

1. Full automated test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/ -v
   ```
2. Zero-shot multi-board CLI evaluation using a `.pt` checkpoint:
   ```powershell
   .\.venv\Scripts\python.exe -m src.evaluate --agent checkpoints/smoke_6x6_latest.pt --zero-shot-suite --games 20
   ```
3. Live browser verification (`http://localhost:8000`):
   - Launch `.\.venv\Scripts\python.exe -m uvicorn src.web.server:app --port 8000`.
   - Select a `.pt` checkpoint from the dropdown.
   - Verify Q-value heatmap (`H`), exact hover tooltips, Top-3 highlights, X-Ray (`X`), Human+Hint live Q-recomputation, right-click visual flags, Find Next Loss (`L`), and zero-shot board resizing (`6×6` → `9×9` → `16×16` → `16×30`).

**Before finishing this phase (mandatory exit gate):**
1. Update [docs/ARCHITECTURE.md](../ARCHITECTURE.md) to reflect final `.pt` checkpoint hot-reloading, zero-shot evaluation flow, and mark all components complete.
2. Record any final integration decisions, failure-mode findings, or trade-offs as a new ADR in [docs/DECISION_PROCESS.md](../DECISION_PROCESS.md).
3. Update the status table in [docs/README.md](../README.md) (`Phase 4` → `[x]`).
4. Commit and push to `origin main`.
