# Phase 3 — Headless Training Loop, Dual Logging & Smoke Test

**Prerequisites:** Phase 2 complete (`MinesweeperFCN`, `ReplayBuffer`, `DDQNAgent`, `tests/test_agent.py` passing).  
**Required Reading:** [SPEC.md](../../SPEC.md) Sections 1, 2, and 4.2, [ARCHITECTURE.md](../ARCHITECTURE.md), and [DECISION_PROCESS.md](../DECISION_PROCESS.md).

---

## Objective
Build the 100% headless training entry point (`src/train.py`) with YAML config support, `--init-from` (cross-board warm-start) and `--resume` CLI flags, periodic deterministic evaluation, checkpointing, dual CSV + TensorBoard logging, and validate it end-to-end with a local CPU smoke test on `6×6`.

---

## Files to Create / Modify

### 1. `src/train.py`
CLI interface:
```powershell
python -m src.train `
  --config configs/board_6x6.yaml `
  [--episodes 200] `
  [--init-from checkpoints/best_6x6.pt] `
  [--resume checkpoints/ep_010000.pt] `
  [--device auto|cpu|cuda] `
  [--run-name custom_name]
```

Core features:
- **Strict Process Decoupling:** No web/GUI imports. Runs headless at max throughput.
- **Config Loading:** Reads YAML (`configs/board_6x6.yaml` or `configs/board_9x9.yaml`), allowing CLI overrides for `--episodes`, `--device`, `--run-name`, `--seed`.
- **Warm-Start & Resume:**
  - `--init-from`: loads `model_state_dict` into `online_net` & `target_net` (`weights_only=True`) so a `6×6` model can warm-start `9×9` training seamlessly.
  - `--resume`: restores full model, target, optimizer, episode/step counters, and current `epsilon`.
- **Training Loop:**
  - Linear (or exponential) epsilon schedule from `eps_start=1.0` → `eps_end=0.01`.
  - Warmup steps before gradient updates (`min_buffer_size`, e.g., `1000` transitions).
  - Update cadence (`train_every`, e.g., every step or every 4 steps) using `ReplayBuffer.sample(batch_size)` with $D_4$ augmentation.
  - LR scheduler: `ReduceLROnPlateau` on eval win rate (or cosine/step decay `1e-3 -> 1e-4`), respecting `lr_min`.
- **Periodic Evaluation & Checkpointing:**
  - Every `eval_every` episodes, run `evaluate_agent` on fixed seeds (`eval_games` games) with greedy (`epsilon=0.0`) policy.
  - Save `checkpoints/best_<H>x<W>.pt` whenever `eval_win_rate` improves.
  - Save periodic checkpoints `checkpoints/<run_name>_ep_<NNNNNN>.pt` every `checkpoint_every` episodes and `checkpoints/<run_name>_latest.pt` on completion/KeyboardInterrupt.
- **Dual Experiment Logging:**
  - **CSV (`logs/<run_name>.csv`):** Always enabled; appends rows with `episode, total_steps, epsilon, lr, train_loss, mean_q, eval_win_rate, eval_safe_cleared_pct, eval_frontier_ratio, elapsed_sec`.
  - **TensorBoard (`runs/<run_name>/`):** Controlled by `logging.tensorboard: true` in YAML (gracefully falls back with a warning if `tensorboard` is not installed).

### 2. `tests/test_train.py` (lightweight integration test)
- Runs a tiny 10-episode training smoke test in `tmp_path` (small buffer/batch) verifying:
  - Checkpoint files are created (`best_*.pt`, `latest.pt`).
  - CSV log file is created and contains valid header + rows.
  - `--init-from` from a `6×6` checkpoint runs cleanly on a `9×9` config.
  - `--resume` continues episode numbering without error.

---

## Verification & Exit Gate

1. Integration & full test suite:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests/ -v
   ```
2. Local CPU smoke run on `6×6`:
   ```powershell
   .\.venv\Scripts\python.exe -m src.train --config configs/board_6x6.yaml --episodes 200 --run-name smoke_6x6
   ```
   Verify:
   - `checkpoints/smoke_6x6_latest.pt` (and/or `best_6x6.pt`) exists.
   - `logs/smoke_6x6.csv` has valid metrics with no NaNs.
   - `runs/smoke_6x6/` contains TensorBoard event files.

*(Note: Full `6×6` convergence to ≥75% win rate and `9×9` training can be run on your external GPU / Colab using the exact same `python -m src.train --config configs/board_9x9.yaml` command, dropping the resulting `.pt` checkpoint into `checkpoints/`.)*

**Before finishing this phase (mandatory exit gate):**
1. Update [docs/ARCHITECTURE.md](../ARCHITECTURE.md) with `src/train.py`, logging directory schemas (`logs/`, `runs/`), and checkpoint naming/lifecycle.
2. Record any non-trivial training/scheduling/logging decisions or trade-offs as a new ADR in [docs/DECISION_PROCESS.md](../DECISION_PROCESS.md).
3. Update the status table in [docs/README.md](../README.md) (`Phase 3` → `[x]`).
4. Commit and push to `origin main`.
