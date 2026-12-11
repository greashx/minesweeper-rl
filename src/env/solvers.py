"""Baseline solvers for Minesweeper."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from src.env.minesweeper_env import NEIGHBOR_OFFSETS, compute_frontier_mask


class MinesweeperSolver(Protocol):
    """Protocol shared by Minesweeper baseline and learned agents."""

    def select_action(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select a valid flat action index given the current board and mask."""
        ...

    def score_actions(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
    ) -> np.ndarray:
        """Return a (H, W) object array of float scores or None for revealed cells."""
        ...


def _validate_board_and_mask(
    board: np.ndarray, action_mask: np.ndarray
) -> tuple[int, int, np.ndarray]:
    if board.ndim != 2:
        raise ValueError(f"Expected 2D board, got shape {board.shape}")
    rows, cols = board.shape
    mask_arr = np.asarray(action_mask, dtype=np.bool_)
    if mask_arr.shape == (rows * cols,):
        valid_2d = mask_arr.reshape(rows, cols)
    elif mask_arr.shape == (rows, cols):
        valid_2d = mask_arr
    else:
        raise ValueError(
            f"action_mask shape {mask_arr.shape} incompatible with board shape {(rows, cols)}"
        )
    return rows, cols, valid_2d


class RandomValidSolver:
    """Uniform random sampler over unrevealed valid cells."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def score_actions(
        self, board: np.ndarray, action_mask: np.ndarray
    ) -> np.ndarray:
        rows, cols, valid_2d = _validate_board_and_mask(board, action_mask)
        scores = np.full((rows, cols), None, dtype=object)
        scores[valid_2d] = 0.0
        return scores

    def select_action(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> int:
        _, _, valid_2d = _validate_board_and_mask(board, action_mask)
        valid_indices = np.flatnonzero(valid_2d.reshape(-1))
        if valid_indices.size == 0:
            raise ValueError("No valid actions available")
        active_rng = rng if rng is not None else self._rng
        return int(active_rng.choice(valid_indices))

    def __call__(self, obs: np.ndarray, info: dict[str, Any]) -> int:
        return self.select_action(info["board"], info["action_mask"])


class SinglePointSolver:
    """Deterministic single-point constraint solver with frontier fallback."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def _deduce(
        self, board: np.ndarray, valid_2d: np.ndarray
    ) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        rows, cols = board.shape
        clue_cells: list[tuple[int, int, int, list[tuple[int, int]]]] = []
        for r in range(rows):
            for c in range(cols):
                clue = int(board[r, c])
                if not (1 <= clue <= 8):
                    continue
                hidden_neighbors = [
                    (nr, nc)
                    for dr, dc in NEIGHBOR_OFFSETS
                    if 0 <= (nr := r + dr) < rows
                    and 0 <= (nc := c + dc) < cols
                    and valid_2d[nr, nc]
                ]
                if hidden_neighbors:
                    clue_cells.append((r, c, clue, hidden_neighbors))

        guaranteed_safe: set[tuple[int, int]] = set()
        inferred_mines: set[tuple[int, int]] = set()

        changed = True
        while changed:
            changed = False
            for _, _, clue, hidden_neighbors in clue_cells:
                known_mines = 0
                unknown: list[tuple[int, int]] = []
                for cell in hidden_neighbors:
                    if cell in inferred_mines:
                        known_mines += 1
                    elif cell not in guaranteed_safe:
                        unknown.append(cell)

                if not unknown:
                    continue

                if known_mines + len(unknown) == clue:
                    inferred_mines.update(unknown)
                    changed = True
                elif known_mines == clue:
                    guaranteed_safe.update(unknown)
                    changed = True

        return guaranteed_safe, inferred_mines

    def score_actions(
        self, board: np.ndarray, action_mask: np.ndarray
    ) -> np.ndarray:
        rows, cols, valid_2d = _validate_board_and_mask(board, action_mask)
        guaranteed_safe, inferred_mines = self._deduce(board, valid_2d)
        frontier = compute_frontier_mask(board) & valid_2d

        scores = np.full((rows, cols), None, dtype=object)
        for r in range(rows):
            for c in range(cols):
                if not valid_2d[r, c]:
                    continue
                cell = (r, c)
                if cell in guaranteed_safe:
                    scores[r, c] = 1.0
                elif cell in inferred_mines:
                    scores[r, c] = -1.0
                elif frontier[r, c]:
                    scores[r, c] = 0.2
                else:
                    scores[r, c] = 0.0
        return scores

    def select_action(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> int:
        rows, cols, valid_2d = _validate_board_and_mask(board, action_mask)
        valid_flat = valid_2d.reshape(-1)
        if not np.any(valid_flat):
            raise ValueError("No valid actions available")

        scores_flat = self.score_actions(board, valid_2d).reshape(-1)
        best_score = max(
            float(scores_flat[idx]) for idx in np.flatnonzero(valid_flat)
        )
        candidates = np.array(
            [
                idx
                for idx in np.flatnonzero(valid_flat)
                if float(scores_flat[idx]) == best_score
            ],
            dtype=np.int64,
        )
        active_rng = rng if rng is not None else self._rng
        return int(active_rng.choice(candidates))

    def __call__(self, obs: np.ndarray, info: dict[str, Any]) -> int:
        return self.select_action(info["board"], info["action_mask"])
