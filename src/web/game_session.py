"""Live game session state, immutable undo snapshots, and baseline/checkpoint evaluators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.env.minesweeper_env import MinesweeperEnv
from src.env.solvers import MinesweeperSolver, RandomValidSolver, SinglePointSolver

DEFAULT_CHECKPOINTS_DIR = Path(__file__).resolve().parent.parent.parent / "checkpoints"


class ModelEvaluator(Protocol):
    """Pluggable action scorer and selector used by GameSession."""

    name: str

    def score_actions(
        self, board: np.ndarray, action_mask: np.ndarray
    ) -> np.ndarray:
        """Return a (H, W) object array of float scores or None for revealed cells."""
        ...

    def select_action(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select a valid flat action index given the current board and mask."""
        ...


class SolverEvaluator:
    """Adapter wrapping a Phase 1 MinesweeperSolver as a ModelEvaluator."""

    def __init__(self, name: str, solver: MinesweeperSolver) -> None:
        self.name = name
        self._solver = solver

    def score_actions(
        self, board: np.ndarray, action_mask: np.ndarray
    ) -> np.ndarray:
        return self._solver.score_actions(board, action_mask)

    def select_action(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> int:
        return self._solver.select_action(board, action_mask, rng=rng)


def load_checkpoint_evaluator(checkpoint_path: Path) -> ModelEvaluator:
    """Phase 4 hook for loading a PyTorch .pt checkpoint on CPU under no_grad."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    raise NotImplementedError(
        "PyTorch .pt checkpoint loading is implemented in Phase 4."
    )


def _resolve_checkpoint_path(model_name: str, checkpoints_dir: Path) -> Path:
    raw = Path(model_name)
    if raw.is_absolute():
        return raw
    parts = raw.parts
    if parts and parts[0] == "checkpoints":
        rel = Path(*parts[1:]) if len(parts) > 1 else Path()
        return checkpoints_dir / rel
    return checkpoints_dir / raw


def load_evaluator(
    model_name: str,
    checkpoints_dir: Path | None = None,
    seed: int | None = None,
) -> ModelEvaluator:
    """Resolve a baseline solver or .pt checkpoint path into a ModelEvaluator."""
    if model_name == "heuristic":
        return SolverEvaluator("heuristic", SinglePointSolver(seed=seed))
    if model_name == "random":
        return SolverEvaluator("random", RandomValidSolver(seed=seed))
    if model_name.endswith(".pt"):
        ckpt_dir = checkpoints_dir if checkpoints_dir is not None else DEFAULT_CHECKPOINTS_DIR
        resolved = _resolve_checkpoint_path(model_name, ckpt_dir)
        return load_checkpoint_evaluator(resolved)
    raise ValueError(f"Unknown model: {model_name!r}")


@dataclass(frozen=True)
class GameSnapshot:
    """Immutable snapshot of a single game state for exact Undo and Find-Loss."""

    board: np.ndarray
    mines: np.ndarray
    mines_placed: bool
    step_count: int
    safe_cleared: int
    status: str
    reward: float
    last_action: dict[str, Any] | None
    fatal_action: dict[str, Any] | None
    env_rng_state: dict[str, Any]


class GameSession:
    """Manages an active MinesweeperEnv, history stack, evaluator, and diagnostics."""

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        num_mines: int = 10,
        seed: int | None = None,
        model_path: str = "heuristic",
        checkpoints_dir: Path | None = None,
    ) -> None:
        self._checkpoints_dir = (
            Path(checkpoints_dir)
            if checkpoints_dir is not None
            else DEFAULT_CHECKPOINTS_DIR
        )
        self.env: MinesweeperEnv
        self.evaluator: ModelEvaluator
        self.model_name: str = model_path
        self.seed: int | None = seed
        self.history: list[GameSnapshot] = []
        self._rng = np.random.default_rng(seed)
        self._reward: float = 0.0
        self._last_action: dict[str, Any] | None = None
        self._fatal_action: dict[str, Any] | None = None

        self.new_game(
            rows=rows,
            cols=cols,
            mines=num_mines,
            seed=seed,
            model_path=model_path,
        )

    def new_game(
        self,
        rows: int | None = None,
        cols: int | None = None,
        mines: int | None = None,
        seed: int | None = None,
        model_path: str | None = None,
    ) -> dict[str, Any]:
        """Reset the environment with optional board geometry, seed, and model."""
        target_rows = self.env.rows if rows is None else int(rows)
        target_cols = self.env.cols if cols is None else int(cols)
        target_mines = self.env.num_mines if mines is None else int(mines)
        target_model = self.model_name if model_path is None else str(model_path)

        # Validate evaluator and env construction before mutating existing session state.
        evaluator = load_evaluator(
            target_model,
            checkpoints_dir=self._checkpoints_dir,
            seed=seed,
        )
        new_env = MinesweeperEnv(
            rows=target_rows,
            cols=target_cols,
            num_mines=target_mines,
        )
        new_env.reset(seed=seed)

        self.evaluator = evaluator
        self.model_name = target_model
        self.seed = seed
        self.env = new_env
        self._rng = np.random.default_rng(seed)
        self.history = []
        self._reward = 0.0
        self._last_action = None
        self._fatal_action = None
        return self.get_state_payload()

    @staticmethod
    def _capture_snapshot(
        env: MinesweeperEnv,
        reward: float,
        last_action: dict[str, Any] | None,
        fatal_action: dict[str, Any] | None,
    ) -> GameSnapshot:
        return GameSnapshot(
            board=env.board.copy(),
            mines=env.mines.copy(),
            mines_placed=bool(env.mines_placed),
            step_count=int(env.step_count),
            safe_cleared=int(env.safe_cleared),
            status=str(env.status),
            reward=float(reward),
            last_action=copy.deepcopy(last_action),
            fatal_action=copy.deepcopy(fatal_action),
            env_rng_state=copy.deepcopy(env.np_random.bit_generator.state),
        )

    def _restore_snapshot(self, snap: GameSnapshot) -> None:
        self.env.board = snap.board.copy()
        self.env.mines = snap.mines.copy()
        self.env.mines_placed = bool(snap.mines_placed)
        self.env.step_count = int(snap.step_count)
        self.env.safe_cleared = int(snap.safe_cleared)
        self.env.status = str(snap.status)
        self.env.np_random.bit_generator.state = copy.deepcopy(snap.env_rng_state)
        # Recompute cached clue counts so subsequent reveals/flood-fills stay exact.
        if self.env.mines_placed:
            self.env._compute_neighbor_counts()
        else:
            self.env._neighbor_counts.fill(0)

        self._reward = float(snap.reward)
        self._last_action = copy.deepcopy(snap.last_action)
        self._fatal_action = copy.deepcopy(snap.fatal_action)

    def _score_board(self, env: MinesweeperEnv) -> np.ndarray:
        action_mask_flat = (env.board == -1).reshape(-1).astype(np.int8)
        return self.evaluator.score_actions(env.board, action_mask_flat)

    def step_ai(self, epsilon: float = 0.0) -> dict[str, Any]:
        """Run one AI/baseline step (with optional epsilon exploration) and push snapshot."""
        eps = float(epsilon)
        if not (0.0 <= eps <= 1.0):
            raise ValueError(f"epsilon must be in [0.0, 1.0], got {epsilon}")

        if self.env.status != "playing":
            return self.get_state_payload()

        action_mask_flat = (self.env.board == -1).reshape(-1).astype(np.int8)
        valid_indices = np.flatnonzero(action_mask_flat)
        if valid_indices.size == 0:
            return self.get_state_payload()

        scores = self.evaluator.score_actions(self.env.board, action_mask_flat)
        snap = self._capture_snapshot(
            self.env, self._reward, self._last_action, self._fatal_action
        )
        self.history.append(snap)

        if eps > 0.0 and float(self._rng.random()) < eps:
            action = int(self._rng.choice(valid_indices))
        else:
            action = int(
                self.evaluator.select_action(
                    self.env.board, action_mask_flat, rng=self._rng
                )
            )

        r, c = divmod(action, self.env.cols)
        raw_q = scores[r, c]
        action_q = None if raw_q is None else float(raw_q)

        _, reward, _, _, _ = self.env.step(action)
        self._reward = float(reward)
        self._last_action = {"row": int(r), "col": int(c), "q_value": action_q}
        self._fatal_action = None
        return self.get_state_payload()

    def step_human(self, row: int, col: int) -> dict[str, Any]:
        """Execute a manual human click at (row, col) and recompute hints."""
        r = int(row)
        c = int(col)
        if not (0 <= r < self.env.rows and 0 <= c < self.env.cols):
            raise ValueError(
                f"Coordinates ({r}, {c}) out of bounds for {self.env.rows}x{self.env.cols} board"
            )

        if self.env.status != "playing" or self.env.board[r, c] != -1:
            return self.get_state_payload()

        scores = self._score_board(self.env)
        raw_q = scores[r, c]
        action_q = None if raw_q is None else float(raw_q)

        snap = self._capture_snapshot(
            self.env, self._reward, self._last_action, self._fatal_action
        )
        self.history.append(snap)

        action = r * self.env.cols + c
        _, reward, _, _, _ = self.env.step(action)
        self._reward = float(reward)
        self._last_action = {"row": r, "col": c, "q_value": action_q}
        self._fatal_action = None
        return self.get_state_payload()

    def undo(self) -> dict[str, Any]:
        """Pop the most recent snapshot from history and restore exact state."""
        if not self.history:
            return self.get_state_payload()
        snap = self.history.pop()
        self._restore_snapshot(snap)
        return self.get_state_payload()

    def find_loss(self, max_episodes: int = 200) -> dict[str, Any]:
        """Search up to max_episodes greedy games and stop 1 move before a fatal click."""
        max_ep = int(max_episodes)
        if max_ep < 1:
            raise ValueError(f"max_episodes must be >= 1, got {max_episodes}")

        rows, cols, num_mines = self.env.rows, self.env.cols, self.env.num_mines
        max_steps = rows * cols + 5

        for ep_idx in range(max_ep):
            ep_seed = int(self._rng.integers(0, 2**31 - 1))
            ep_rng = np.random.default_rng(ep_seed)
            temp_env = MinesweeperEnv(rows=rows, cols=cols, num_mines=num_mines)
            temp_env.reset(seed=ep_seed)

            ep_history: list[GameSnapshot] = []
            ep_reward = 0.0
            ep_last_action: dict[str, Any] | None = None

            for _ in range(max_steps):
                if temp_env.status != "playing":
                    break

                action_mask_flat = (temp_env.board == -1).reshape(-1).astype(np.int8)
                if not np.any(action_mask_flat):
                    break

                scores = self.evaluator.score_actions(temp_env.board, action_mask_flat)
                snap = self._capture_snapshot(
                    temp_env, ep_reward, ep_last_action, None
                )
                action = int(
                    self.evaluator.select_action(
                        temp_env.board, action_mask_flat, rng=ep_rng
                    )
                )
                r, c = divmod(action, cols)
                raw_q = scores[r, c]
                action_q = None if raw_q is None else float(raw_q)

                _, step_reward, _, _, _ = temp_env.step(action)
                if temp_env.status == "lost":
                    self._restore_snapshot(snap)
                    self.history = ep_history
                    self._fatal_action = {
                        "row": int(r),
                        "col": int(c),
                        "q_value": action_q,
                    }
                    payload = self.get_state_payload()
                    payload["found_loss"] = True
                    payload["episodes_searched"] = ep_idx + 1
                    return payload

                ep_history.append(snap)
                ep_reward = float(step_reward)
                ep_last_action = {"row": int(r), "col": int(c), "q_value": action_q}

        payload = self.get_state_payload()
        payload["found_loss"] = False
        payload["episodes_searched"] = max_ep
        return payload

    def get_state_payload(self) -> dict[str, Any]:
        """Serialize the current board, mines, Q-values, top-k candidates, and metrics."""
        rows, cols = self.env.rows, self.env.cols
        is_playing = self.env.status == "playing"

        if is_playing:
            action_mask_2d = (self.env.board == -1).astype(np.int8)
            scores_obj = self.evaluator.score_actions(self.env.board, action_mask_2d)
        else:
            action_mask_2d = np.zeros((rows, cols), dtype=np.int8)
            scores_obj = np.full((rows, cols), None, dtype=object)

        q_values_list: list[list[float | None]] = []
        candidates: list[tuple[float, int, int]] = []
        for r in range(rows):
            row_scores: list[float | None] = []
            for c in range(cols):
                if not is_playing or action_mask_2d[r, c] == 0:
                    row_scores.append(None)
                else:
                    val = scores_obj[r, c]
                    if val is None:
                        row_scores.append(None)
                    else:
                        fval = float(val)
                        row_scores.append(fval)
                        candidates.append((fval, r, c))
            q_values_list.append(row_scores)

        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        top_k = [
            {"row": r, "col": c, "q_value": score}
            for score, r, c in candidates[:3]
        ]

        return {
            "rows": int(rows),
            "cols": int(cols),
            "mines_total": int(self.env.num_mines),
            "step": int(self.env.step_count),
            "status": str(self.env.status),
            "reward": float(self._reward),
            "model": str(self.model_name),
            "board": self.env.board.astype(int).tolist(),
            "mines": self.env.mines.astype(int).tolist(),
            "q_values": q_values_list,
            "action_mask": action_mask_2d.astype(int).tolist(),
            "last_action": copy.deepcopy(self._last_action),
            "fatal_action": copy.deepcopy(self._fatal_action),
            "top_k": top_k,
            "metrics": {
                "safe_cleared": int(self.env.safe_cleared),
                "safe_total": int(self.env.safe_total),
            },
            "can_undo": len(self.history) > 0,
        }
