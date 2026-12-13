"""Headless Minesweeper Gymnasium environment and pure-NumPy board utilities."""

from __future__ import annotations

from collections import deque
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def compute_frontier_mask(board: np.ndarray) -> np.ndarray:
    """Return a boolean mask of hidden cells adjacent to at least one revealed cell."""
    if board.ndim != 2:
        raise ValueError(f"Expected 2D board, got shape {board.shape}")

    revealed = board >= 0
    if not np.any(revealed):
        return np.zeros(board.shape, dtype=np.bool_)

    padded = np.pad(revealed, pad_width=1, mode="constant", constant_values=False)
    has_revealed_neighbor = (
        padded[:-2, :-2]
        | padded[:-2, 1:-1]
        | padded[:-2, 2:]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
        | padded[2:, :-2]
        | padded[2:, 1:-1]
        | padded[2:, 2:]
    )
    return (board == -1) & has_revealed_neighbor


def encode_board(
    board: np.ndarray,
    *,
    num_mines: int | None = None,
    include_mine_density: bool = False,
) -> np.ndarray:
    """Encode an int8 board (-1 hidden, 0..8 clue) into a fresh (11|12, H, W) float32 tensor."""
    if board.ndim != 2:
        raise ValueError(f"Expected 2D board, got shape {board.shape}")

    rows, cols = board.shape
    num_channels = 12 if include_mine_density else 11
    encoded = np.zeros((num_channels, rows, cols), dtype=np.float32)
    encoded[0] = (board == -1).astype(np.float32)
    for clue in range(9):
        encoded[clue + 1] = (board == clue).astype(np.float32)
    encoded[10] = compute_frontier_mask(board).astype(np.float32)
    if include_mine_density:
        if num_mines is None:
            raise ValueError("num_mines is required when include_mine_density=True")
        unrevealed = max(1, int(np.count_nonzero(board == -1)))
        density = float(np.clip(float(num_mines) / float(unrevealed), 0.0, 1.0))
        encoded[11].fill(density)
    return encoded


class MinesweeperEnv(gym.Env):
    """Deterministic, headless Gymnasium Minesweeper environment."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        num_mines: int = 10,
        render_mode: str | None = None,
        include_mine_density: bool = False,
    ) -> None:
        super().__init__()
        if rows < 2 or cols < 2:
            raise ValueError(f"rows and cols must be >= 2, got ({rows}, {cols})")
        if not (1 <= num_mines < rows * cols):
            raise ValueError(
                f"num_mines must satisfy 1 <= num_mines < rows * cols ({rows * cols}), got {num_mines}"
            )
        if render_mode not in (None, "ansi"):
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")

        self.rows = int(rows)
        self.cols = int(cols)
        self.num_mines = int(num_mines)
        self.render_mode = render_mode
        self.include_mine_density = bool(include_mine_density)
        self.safe_total = self.rows * self.cols - self.num_mines

        num_channels = 12 if self.include_mine_density else 11
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(num_channels, self.rows, self.cols),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.rows * self.cols)

        self.board = np.full((self.rows, self.cols), -1, dtype=np.int8)
        self.mines = np.zeros((self.rows, self.cols), dtype=np.bool_)
        self._neighbor_counts = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.mines_placed = False
        self.step_count = 0
        self.status = "playing"
        self.safe_cleared = 0

    def _encode_obs(self) -> np.ndarray:
        return encode_board(
            self.board,
            num_mines=self.num_mines,
            include_mine_density=self.include_mine_density,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset board state and return initial observation and info dict."""
        super().reset(seed=seed)
        self.board.fill(-1)
        self.mines.fill(False)
        self._neighbor_counts.fill(0)
        self.mines_placed = False
        self.step_count = 0
        self.status = "playing"
        self.safe_cleared = 0
        return self._encode_obs(), self._build_info()

    def set_mines(self, mines: np.ndarray) -> None:
        """Set a custom mine layout for controlled testing or snapshot restoration."""
        mines_arr = np.asarray(mines, dtype=np.bool_)
        if mines_arr.shape != (self.rows, self.cols):
            raise ValueError(
                f"Expected mines shape {(self.rows, self.cols)}, got {mines_arr.shape}"
            )
        mine_count = int(np.count_nonzero(mines_arr))
        if mine_count != self.num_mines:
            raise ValueError(
                f"Expected {self.num_mines} mines, got {mine_count}"
            )
        self.mines = mines_arr.copy()
        self.mines_placed = True
        self._compute_neighbor_counts()

    def _compute_neighbor_counts(self) -> None:
        padded = np.pad(
            self.mines.astype(np.int8),
            pad_width=1,
            mode="constant",
            constant_values=0,
        )
        counts = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        )
        self._neighbor_counts = counts.astype(np.int8)

    def _place_mines(self, first_row: int, first_col: int) -> None:
        safe_zone = {
            (nr, nc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if 0 <= (nr := first_row + dr) < self.rows
            and 0 <= (nc := first_col + dc) < self.cols
        }
        total_cells = self.rows * self.cols
        if total_cells - len(safe_zone) >= self.num_mines:
            excluded = {r * self.cols + c for r, c in safe_zone}
        else:
            # Fall back to single-tile safety when board is too dense for a 3x3 safe zone.
            excluded = {first_row * self.cols + first_col}

        candidates = np.array(
            [idx for idx in range(total_cells) if idx not in excluded],
            dtype=np.int64,
        )
        chosen = self.np_random.choice(candidates, size=self.num_mines, replace=False)

        self.mines.fill(False)
        flat_mines = self.mines.reshape(-1)
        flat_mines[chosen] = True
        self.mines_placed = True
        self._compute_neighbor_counts()

    def _is_frontier_cell(self, r: int, c: int) -> bool:
        for dr, dc in NEIGHBOR_OFFSETS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.board[nr, nc] >= 0:
                return True
        return False

    def _reveal_bfs(self, start_r: int, start_c: int) -> int:
        clue = int(self._neighbor_counts[start_r, start_c])
        self.board[start_r, start_c] = clue
        revealed_count = 1
        if clue != 0:
            return revealed_count

        queue: deque[tuple[int, int]] = deque([(start_r, start_c)])
        while queue:
            r, c = queue.popleft()
            for dr, dc in NEIGHBOR_OFFSETS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                    continue
                if self.board[nr, nc] != -1 or self.mines[nr, nc]:
                    continue
                nbr_clue = int(self._neighbor_counts[nr, nc])
                self.board[nr, nc] = nbr_clue
                revealed_count += 1
                if nbr_clue == 0:
                    queue.append((nr, nc))
        return revealed_count

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute a single click-to-reveal action."""
        action_int = int(action)
        if not (0 <= action_int < self.rows * self.cols):
            raise ValueError(
                f"Action {action_int} out of bounds for space Discrete({self.rows * self.cols})"
            )

        if self.status != "playing":
            return (
                self._encode_obs(),
                0.0,
                True,
                False,
                self._build_info(was_frontier=False, invalid_action=True),
            )

        r, c = divmod(action_int, self.cols)
        if self.board[r, c] != -1:
            return (
                self._encode_obs(),
                0.0,
                False,
                False,
                self._build_info(was_frontier=False, invalid_action=True),
            )

        is_first_move = self.step_count == 0
        if not self.mines_placed:
            self._place_mines(r, c)

        was_frontier = False if is_first_move else self._is_frontier_cell(r, c)
        self.step_count += 1

        if self.mines[r, c]:
            self.status = "lost"
            return (
                self._encode_obs(),
                -1.0,
                True,
                False,
                self._build_info(was_frontier=was_frontier, invalid_action=False),
            )

        newly_revealed = self._reveal_bfs(r, c)
        self.safe_cleared += newly_revealed

        if self.safe_cleared == self.safe_total:
            self.status = "won"
            reward = 1.0
            terminated = True
        elif is_first_move:
            reward = 0.0
            terminated = False
        elif was_frontier:
            reward = 0.3
            terminated = False
        else:
            reward = -0.3
            terminated = False

        return (
            self._encode_obs(),
            float(reward),
            bool(terminated),
            False,
            self._build_info(was_frontier=was_frontier, invalid_action=False),
        )

    def _build_info(
        self,
        *,
        was_frontier: bool | None = None,
        invalid_action: bool | None = None,
    ) -> dict[str, Any]:
        info: dict[str, Any] = {
            "action_mask": (self.board == -1).reshape(-1).astype(np.int8),
            "board": self.board.copy(),
            "status": self.status,
            "safe_cleared": int(self.safe_cleared),
            "safe_total": int(self.safe_total),
        }
        if was_frontier is not None:
            info["was_frontier"] = bool(was_frontier)
        if invalid_action is not None:
            info["invalid_action"] = bool(invalid_action)
        return info

    def render(self) -> str | None:
        """Render the visible board as an ASCII grid when render_mode == 'ansi'."""
        if self.render_mode != "ansi":
            return None
        lines = []
        for r in range(self.rows):
            row_chars = [
                "." if self.board[r, c] == -1 else str(int(self.board[r, c]))
                for c in range(self.cols)
            ]
            lines.append(" ".join(row_chars))
        return "\n".join(lines)
