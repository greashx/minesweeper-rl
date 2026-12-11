# Phase 2 — Fully Convolutional Network & Masked Double DQN Core

**Prerequisites:** Phase 1 & Phase 1.5 complete and passing `pytest`.  
**Required Reading:** [SPEC.md](../../SPEC.md) Section 4.2, [ARCHITECTURE.md](../ARCHITECTURE.md), and [DECISION_PROCESS.md](../DECISION_PROCESS.md).

---

## Objective
Install CPU-only PyTorch + TensorBoard locally, and implement the board-size-invariant Fully Convolutional Q-Network (`MinesweeperFCN`), compact `int8` replay buffer with $D_4$ dihedral symmetry augmentation, Masked Double DQN agent, and thorough PyTorch unit tests.

---

## Dependency Installation (Local CPU-Only)
```powershell
.\.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install tensorboard
```

---

## Files to Create

### 1. `src/agent/__init__.py` & `src/agent/network.py`
Implement `MinesweeperFCN(nn.Module)`:
- Constructor: `MinesweeperFCN(in_channels: int = 11, hidden_channels: int = 128, num_layers: int = 5)`
- Trunk: `num_layers` sequential `nn.Conv2d(c_in, hidden_channels, kernel_size=3, padding=1)` + `nn.ReLU(inplace=True)`.
  - **No pooling, no BatchNorm** (avoids non-stationary batch stats destabilizing Q-targets).
- Output head: `nn.Conv2d(hidden_channels, 1, kernel_size=1)`.
- `forward(x: torch.Tensor) -> torch.Tensor`:
  - Input `(B, 11, H, W)` → output `(B, H * W)` flattened Q-values.
  - Works zero-shot on arbitrary `(H, W)` dimensions (`6×6`, `9×9`, `16×16`, `16×30`).
- Use Kaiming normal initialization for conv layers.

### 2. `src/agent/replay_buffer.py`
Implement `ReplayBuffer`:
- Fixed-capacity ring buffer (`capacity: int = 100_000`) preallocated with NumPy arrays:
  - `states`: `(capacity, H, W)` `np.int8`
  - `next_states`: `(capacity, H, W)` `np.int8`
  - `actions`: `(capacity,)` `np.int32`
  - `rewards`: `(capacity,)` `np.float32`
  - `dones`: `(capacity,)` `np.bool_`
- `push(state_board: np.ndarray, action: int, reward: float, next_board: np.ndarray, done: bool)`
- **Vectorized / fast `D4` dihedral symmetry augmentation** on `sample(batch_size, rng)`:
  - For square boards (`H == W`): apply all 8 symmetries (`k ∈ {0, 1, 2, 3}` 90° rotations × `flip ∈ {False, True}`).
  - For non-square boards (`H != W`): restrict rotations to `k ∈ {0, 2}` (0° / 180°) × `flip ∈ {False, True}` so `(H, W)` shape is preserved.
  - Transform `(state, action_rc, next_state)` jointly so `action` index maps to the exact transformed `(r', c')` cell.
  - Encode `states` and `next_states` on the fly via `encode_board` (or vectorized batch encoder) into `(B, 11, H, W)` `float32`, and compute `next_action_mask = (next_states == -1).reshape(B, -1)`.
  - Return a dictionary/namedtuple of NumPy arrays (or tensors) `(obs, actions, rewards, next_obs, next_masks, dones)`.

### 3. `src/agent/ddqn_agent.py`
Implement `DDQNAgent`:
- Automatic device resolution: `"auto"` → `cuda` if `torch.cuda.is_available()` else `"cpu"`.
- Maintains `online_net` and `target_net` (`MinesweeperFCN`), `optimizer = Adam(lr=1e-3)`, `loss_fn = nn.SmoothL1Loss()`.
- Hyperparameters: `gamma=0.15`, `tau=0.005`, `grad_clip=1.0`, `hard_sync_every=None` (optional alternative to soft Polyak update).
- `select_action(obs: np.ndarray, action_mask: np.ndarray, epsilon: float, rng) -> int`:
  - With probability `epsilon`: sample uniformly from `np.flatnonzero(action_mask)`.
  - Otherwise: compute `q = online_net(obs)` under `torch.no_grad()`, mask invalid cells with `-1e9`, return `int(argmax)`.
- `predict_q_values(obs: np.ndarray, action_mask: np.ndarray) -> np.ndarray`:
  - Convenience inference method returning raw Q-values `(H * W,)` under `torch.no_grad()` (used by `evaluate.py` and Phase 4 web debugger).
- `update(batch) -> dict[str, float]`:
  - Double DQN target with **strict invalid-action masking**:
    1. `next_q_online = online_net(next_obs).masked_fill(~next_masks, -1e9)`
    2. `best_next_actions = next_q_online.argmax(dim=1, keepdim=True)`
    3. `next_q_target = target_net(next_obs).gather(1, best_next_actions).squeeze(1)`
    4. Guard terminal/all-masked states: `target = rewards + gamma * (1.0 - dones) * next_q_target` (ensure zeroed if `next_masks` has no valid tiles).
  - Compute `SmoothL1Loss(q_selected, target)`, backprop, `clip_grad_norm_(online_net.parameters(), grad_clip)`, `optimizer.step()`, soft-update `target_net`.
  - Return `{"loss": float, "mean_q": float, "max_q": float}`.
- **Portable Checkpointing:**
  - `save_checkpoint(path, metadata=None)` saving `model_state_dict`, `target_state_dict`, `optimizer_state_dict`, `config` (`in_channels`, `hidden_channels`, `num_layers`), and `metadata` (episode, step, epsilon, best_win_rate).
  - `load_checkpoint(path, weights_only: bool = False)` supporting:
    - `weights_only=True` (`--init-from`): loads `model_state_dict` into both `online_net` and `target_net`, keeping fresh optimizer/counters.
    - `weights_only=False` (`--resume`): restores full training state.

### 4. `tests/test_agent.py`
Verify:
- **Board-size invariance:** `MinesweeperFCN` forward pass produces exact `(B, H * W)` shapes for `6×6`, `9×9`, `16×16`, and `16×30`.
- **$D_4$ symmetry correctness:** For every `(k, flip)` transform, verify that `transformed_board[r', c'] == original_board[r, c]` and `next_mask[a'] == original_next_mask[a]`.
- **Masked action selection:** Even when revealed tiles have Q-values `+1e6` and valid tiles have `-10.0`, greedy `select_action` never picks a revealed tile.
- **Masked Double DQN target:** Verify that setting `Q_online` and `Q_target` to `+1e6` on revealed cells in `next_state` produces **zero** effect on the Bellman target `y` and gradient.
- **Single-batch overfit check:** 100 gradient steps on a fixed mini-batch reduces Huber loss dramatically (e.g., >80% reduction) with zero `NaN` or `Inf` in weights/loss.
- **Checkpoint round-trip:** Both `weights_only=True` and `weights_only=False` restore cleanly.

---

## Verification & Exit Gate

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
All tests in `test_env.py`, `test_web.py`, and `test_agent.py` must pass 100%.

**Before finishing this phase (mandatory exit gate):**
1. Update [docs/ARCHITECTURE.md](../ARCHITECTURE.md) with the implemented `src/agent/` modules, $D_4$ buffer layout, and `.pt` checkpoint schema.
2. Record any non-trivial RL/implementation decisions or trade-offs as a new ADR in [docs/DECISION_PROCESS.md](../DECISION_PROCESS.md).
3. Update the status table in [docs/README.md](../README.md) (`Phase 2` → `[x]`).
4. Commit and push to `origin main`.
