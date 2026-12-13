"""Compact int8 replay buffer with on-the-fly encoding and D4 symmetry augmentation."""

from __future__ import annotations

import numpy as np


def encode_boards_batch(
    boards: np.ndarray,
    *,
    num_mines: int | None = None,
    include_mine_density: bool = False,
) -> np.ndarray:
    """Vectorized batch encoder matching ``src.env.minesweeper_env.encode_board``.

    Args:
        boards: Integer array of shape ``(B, H, W)`` with ``-1`` for hidden cells and ``0..8``
            for revealed clues.
        num_mines: Total mines on the board (required when ``include_mine_density=True``).
        include_mine_density: When True, appends channel 11 with global mine density
            ``clip(num_mines / max(1, unrevealed), 0, 1)``.

    Returns:
        ``np.float32`` tensor of shape ``(B, 11, H, W)`` or ``(B, 12, H, W)``.
    """
    arr = np.asarray(boards)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D batch of boards (B, H, W), got shape {arr.shape}")

    batch_size, rows, cols = arr.shape
    num_channels = 12 if include_mine_density else 11
    encoded = np.zeros((batch_size, num_channels, rows, cols), dtype=np.float32)
    encoded[:, 0] = (arr == -1).astype(np.float32)
    for clue in range(9):
        encoded[:, clue + 1] = (arr == clue).astype(np.float32)

    revealed = arr >= 0
    if np.any(revealed):
        padded = np.pad(
            revealed,
            pad_width=((0, 0), (1, 1), (1, 1)),
            mode="constant",
            constant_values=False,
        )
        has_revealed_neighbor = (
            padded[:, :-2, :-2]
            | padded[:, :-2, 1:-1]
            | padded[:, :-2, 2:]
            | padded[:, 1:-1, :-2]
            | padded[:, 1:-1, 2:]
            | padded[:, 2:, :-2]
            | padded[:, 2:, 1:-1]
            | padded[:, 2:, 2:]
        )
        encoded[:, 10] = ((arr == -1) & has_revealed_neighbor).astype(np.float32)

    if include_mine_density:
        if num_mines is None:
            raise ValueError("num_mines is required when include_mine_density=True")
        unrevealed = np.maximum(1, (arr == -1).sum(axis=(1, 2))).astype(np.float32)
        density = np.clip(float(num_mines) / unrevealed, 0.0, 1.0)
        encoded[:, 11] = density[:, None, None]

    return encoded


def _validate_d4_params(rows: int, cols: int, k: int) -> None:
    if k not in (0, 1, 2, 3):
        raise ValueError(f"Rotation count k must be in {{0, 1, 2, 3}}, got {k}")
    if rows != cols and k in (1, 3):
        raise ValueError(
            f"90/270-degree rotations (k={k}) are invalid for non-square shape ({rows}, {cols})"
        )


def apply_d4_board(board: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Apply a D4 symmetry transform (rotate by ``k * 90`` deg, optional horizontal flip).

    Supports 2D ``(H, W)`` boards or 3D ``(B, H, W)`` batches and returns a contiguous array.
    """
    arr = np.asarray(board)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D board array, got shape {arr.shape}")
    rows, cols = arr.shape[-2], arr.shape[-1]
    _validate_d4_params(rows, cols, k)

    out = np.rot90(arr, k=k, axes=(-2, -1)) if k != 0 else arr
    if flip:
        out = out[..., :, ::-1]
    return np.ascontiguousarray(out)


def transform_d4_action(
    action: int | np.ndarray,
    rows: int,
    cols: int,
    k: int,
    flip: bool,
) -> int | np.ndarray:
    """Map flattened row-major action index(es) under the same D4 transform as ``apply_d4_board``."""
    _validate_d4_params(rows, cols, k)

    is_scalar = np.ndim(action) == 0
    act_arr = np.asarray(action)
    r = act_arr // cols
    c = act_arr % cols

    if k == 0:
        r1, c1 = r, c
    elif k == 1:
        r1, c1 = cols - 1 - c, r
    elif k == 2:
        r1, c1 = rows - 1 - r, cols - 1 - c
    else:  # k == 3
        r1, c1 = c, rows - 1 - r

    if flip:
        c1 = cols - 1 - c1

    transformed = r1 * cols + c1
    if is_scalar:
        return int(transformed)
    return transformed.astype(act_arr.dtype, copy=False)


class ReplayBuffer:
    """Fixed-capacity ``int8`` ring buffer with on-the-fly encoding and D4 augmentation."""

    def __init__(
        self,
        capacity: int = 100_000,
        rows: int = 9,
        cols: int = 9,
        *,
        num_mines: int | None = None,
        include_mine_density: bool = False,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if rows < 2 or cols < 2:
            raise ValueError(f"rows and cols must be >= 2, got ({rows}, {cols})")
        if include_mine_density and num_mines is None:
            raise ValueError("num_mines is required when include_mine_density=True")

        self.capacity = int(capacity)
        self.rows = int(rows)
        self.cols = int(cols)
        self.num_mines = int(num_mines) if num_mines is not None else None
        self.include_mine_density = bool(include_mine_density)
        self.num_actions = self.rows * self.cols

        self.states = np.empty((self.capacity, self.rows, self.cols), dtype=np.int8)
        self.next_states = np.empty((self.capacity, self.rows, self.cols), dtype=np.int8)
        self.actions = np.empty((self.capacity,), dtype=np.int32)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.dones = np.empty((self.capacity,), dtype=np.bool_)

        self._pos = 0
        self._size = 0
        self._mine_slots = np.empty((self.capacity,), dtype=np.int32)
        self._slot_to_mine_pos = np.full((self.capacity,), -1, dtype=np.int32)
        self._mine_count = 0

    def __len__(self) -> int:
        return self._size

    @property
    def mine_count(self) -> int:
        """Number of terminal mine-hit transitions currently stored in the buffer."""
        return self._mine_count

    def push(
        self,
        state_board: np.ndarray,
        action: int,
        reward: float,
        next_board: np.ndarray,
        done: bool,
    ) -> None:
        """Insert a single transition into the ring buffer."""
        state_arr = np.asarray(state_board, dtype=np.int8)
        next_arr = np.asarray(next_board, dtype=np.int8)
        if state_arr.shape != (self.rows, self.cols):
            raise ValueError(
                f"Expected state_board shape {(self.rows, self.cols)}, got {state_arr.shape}"
            )
        if next_arr.shape != (self.rows, self.cols):
            raise ValueError(
                f"Expected next_board shape {(self.rows, self.cols)}, got {next_arr.shape}"
            )
        action_int = int(action)
        if not (0 <= action_int < self.num_actions):
            raise ValueError(
                f"action must be in [0, {self.num_actions}), got {action_int}"
            )

        idx = self._pos
        old_mine_pos = int(self._slot_to_mine_pos[idx])
        if old_mine_pos != -1:
            last_pos = self._mine_count - 1
            if old_mine_pos != last_pos:
                moved_slot = int(self._mine_slots[last_pos])
                self._mine_slots[old_mine_pos] = moved_slot
                self._slot_to_mine_pos[moved_slot] = old_mine_pos
            self._slot_to_mine_pos[idx] = -1
            self._mine_count = last_pos

        np.copyto(self.states[idx], state_arr)
        np.copyto(self.next_states[idx], next_arr)
        self.actions[idx] = action_int
        self.rewards[idx] = float(reward)
        self.dones[idx] = bool(done)

        if bool(done) and float(reward) <= -0.5:
            pos = self._mine_count
            self._mine_slots[pos] = idx
            self._slot_to_mine_pos[idx] = pos
            self._mine_count = pos + 1

        self._pos = (self._pos + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
        augment: bool = True,
        mine_sample_ratio: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Sample a mini-batch with optional D4 augmentation and mine-hit oversampling."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not (0.0 <= mine_sample_ratio <= 1.0):
            raise ValueError(
                f"mine_sample_ratio must be in [0, 1], got {mine_sample_ratio}"
            )
        if self._size < batch_size:
            raise ValueError(
                f"Cannot sample {batch_size} transitions from buffer of size {self._size}"
            )

        generator = rng if rng is not None else np.random.default_rng()
        if mine_sample_ratio > 0.0 and self._mine_count > 0:
            n_mine = min(batch_size, max(1, int(round(batch_size * mine_sample_ratio))))
            n_uniform = batch_size - n_mine
            mine_choices = self._mine_slots[
                generator.integers(0, self._mine_count, size=n_mine)
            ]
            if n_uniform > 0:
                uniform_choices = generator.integers(0, self._size, size=n_uniform)
                indices = np.concatenate([mine_choices, uniform_choices])
            else:
                indices = mine_choices
        else:
            indices = generator.integers(0, self._size, size=batch_size)

        states = self.states[indices].copy()
        next_states = self.next_states[indices].copy()
        actions = self.actions[indices].copy()
        rewards = self.rewards[indices].copy()
        dones = self.dones[indices].copy()

        if augment:
            rotations = (0, 1, 2, 3) if self.rows == self.cols else (0, 2)
            symmetries = [(k, flip) for k in rotations for flip in (False, True)]
            sym_ids = generator.integers(0, len(symmetries), size=batch_size)

            for sym_idx, (k, flip) in enumerate(symmetries):
                if k == 0 and not flip:
                    continue
                sel = sym_ids == sym_idx
                if np.any(sel):
                    states[sel] = apply_d4_board(states[sel], k=k, flip=flip)
                    next_states[sel] = apply_d4_board(next_states[sel], k=k, flip=flip)
                    actions[sel] = transform_d4_action(
                        actions[sel],
                        rows=self.rows,
                        cols=self.cols,
                        k=k,
                        flip=flip,
                    )

        obs = encode_boards_batch(
            states,
            num_mines=self.num_mines,
            include_mine_density=self.include_mine_density,
        )
        next_obs = encode_boards_batch(
            next_states,
            num_mines=self.num_mines,
            include_mine_density=self.include_mine_density,
        )
        next_masks = (next_states == -1).reshape(batch_size, self.num_actions)

        return {
            "obs": obs,
            "actions": actions,
            "rewards": rewards,
            "next_obs": next_obs,
            "next_masks": next_masks,
            "dones": dones,
        }
