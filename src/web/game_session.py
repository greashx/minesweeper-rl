"""Live game session state, immutable undo snapshots, and baseline/checkpoint evaluators."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Protocol

import numpy as np

from src.env.minesweeper_env import MinesweeperEnv, encode_board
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


class CheckpointEvaluator:
    """CPU ``MinesweeperFCN`` inference evaluator with single-board pass caching."""

    def __init__(
        self,
        name: str,
        model: Any,
        checkpoint_path: Path,
        mtime_ns: int,
        file_size: int,
        metadata: dict[str, Any] | None = None,
        include_mine_density: bool = False,
    ) -> None:
        self.name = name
        self._model = model
        self.checkpoint_path = checkpoint_path
        self.mtime_ns = int(mtime_ns)
        self.file_size = int(file_size)
        self.metadata = dict(metadata) if metadata is not None else {}
        self.include_mine_density = bool(include_mine_density)
        board_meta = self.metadata.get("board")
        self._num_mines: int | None = (
            int(board_meta["num_mines"])
            if isinstance(board_meta, dict) and "num_mines" in board_meta
            else None
        )
        self._last_board_key: tuple[tuple[int, int], int | None, bytes] | None = None
        self._last_q_2d: np.ndarray | None = None

    def set_num_mines(self, num_mines: int) -> None:
        self._num_mines = int(num_mines)

    def _predict_q_2d(self, board: np.ndarray) -> np.ndarray:
        """Run a CPU ``torch.no_grad()`` forward pass, reusing the last board result."""
        board_arr = np.ascontiguousarray(board, dtype=np.int8)
        rows, cols = board_arr.shape
        mine_count = self._num_mines if self.include_mine_density else None
        cache_key = ((int(rows), int(cols)), mine_count, board_arr.tobytes())
        if self._last_board_key == cache_key and self._last_q_2d is not None:
            return self._last_q_2d

        import torch

        obs = encode_board(
            board_arr,
            num_mines=mine_count if mine_count is not None else max(1, (rows * cols) // 8),
            include_mine_density=self.include_mine_density,
        )
        obs_t = torch.from_numpy(obs).unsqueeze(0)
        with torch.no_grad():
            q_flat = self._model(obs_t).squeeze(0).cpu().numpy()
        q_2d = np.asarray(q_flat, dtype=np.float32).reshape(rows, cols)
        self._last_board_key = cache_key
        self._last_q_2d = q_2d
        return q_2d

    def score_actions(
        self, board: np.ndarray, action_mask: np.ndarray
    ) -> np.ndarray:
        q_2d = self._predict_q_2d(board)
        rows, cols = q_2d.shape
        mask_2d = np.asarray(action_mask, dtype=np.bool_).reshape(rows, cols)
        scores = np.full((rows, cols), None, dtype=object)
        for r in range(rows):
            for c in range(cols):
                if mask_2d[r, c]:
                    scores[r, c] = float(q_2d[r, c])
        return scores

    def select_action(
        self,
        board: np.ndarray,
        action_mask: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> int:
        del rng
        mask_flat = np.asarray(action_mask, dtype=np.bool_).reshape(-1)
        if not np.any(mask_flat):
            raise ValueError("action_mask contains no valid actions")
        q_flat = self._predict_q_2d(board).reshape(-1)
        masked_q = np.where(mask_flat, q_flat, -np.inf)
        return int(np.argmax(masked_q))


_CHECKPOINT_CACHE_LOCK = threading.Lock()
_CHECKPOINT_CACHE: dict[Path, tuple[int, int, CheckpointEvaluator]] = {}


def clear_checkpoint_cache() -> None:
    """Clear the cached CPU checkpoint evaluators."""
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_CACHE.clear()


def load_checkpoint_evaluator(
    checkpoint_path: Path, display_name: str | None = None
) -> CheckpointEvaluator:
    """Load a PyTorch ``.pt`` checkpoint on CPU under ``no_grad`` with mtime/size caching."""
    raw_path = Path(checkpoint_path)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    resolved = raw_path.resolve()
    stat = resolved.stat()
    mtime_ns = int(stat.st_mtime_ns)
    file_size = int(stat.st_size)

    with _CHECKPOINT_CACHE_LOCK:
        cached = _CHECKPOINT_CACHE.get(resolved)
        if cached is not None and cached[0] == mtime_ns and cached[1] == file_size:
            return cached[2]

    import torch
    from src.agent.network import build_network

    try:
        checkpoint = torch.load(resolved, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Invalid checkpoint file '{checkpoint_path}': {exc}") from exc

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(
            f"Invalid checkpoint file '{checkpoint_path}': missing 'model_state_dict'"
        )

    cfg = checkpoint.get("config") or {}
    try:
        in_channels = int(cfg.get("in_channels", 11))
        hidden_channels = int(cfg.get("hidden_channels", 128))
        num_layers = int(cfg.get("num_layers", 5))
        arch = str(cfg.get("arch", "fcn"))
        dual_head = bool(cfg.get("dual_head", False))
        safe_threshold = float(cfg.get("safe_threshold", 0.99))
        win_alpha = float(cfg.get("win_alpha", 0.35))
        model = build_network(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            arch=arch,
            dual_head=dual_head,
            safe_threshold=safe_threshold,
            win_alpha=win_alpha,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise ValueError(
            f"Failed to load model weights from '{checkpoint_path}': {exc}"
        ) from exc

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    evaluator = CheckpointEvaluator(
        name=display_name or raw_path.name,
        model=model,
        checkpoint_path=resolved,
        mtime_ns=mtime_ns,
        file_size=file_size,
        metadata=checkpoint.get("metadata"),
        include_mine_density=(in_channels == 12),
    )
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_CACHE[resolved] = (mtime_ns, file_size, evaluator)
    return evaluator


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
        return load_checkpoint_evaluator(resolved, display_name=model_name)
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
        if isinstance(self.evaluator, CheckpointEvaluator):
            self.evaluator.set_num_mines(target_mines)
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

    def _refresh_evaluator_if_needed(self) -> None:
        if isinstance(self.evaluator, CheckpointEvaluator) and self.evaluator.checkpoint_path.is_file():
            stat = self.evaluator.checkpoint_path.stat()
            if (int(stat.st_mtime_ns), int(stat.st_size)) != (
                self.evaluator.mtime_ns,
                self.evaluator.file_size,
            ):
                self.evaluator = load_checkpoint_evaluator(
                    self.evaluator.checkpoint_path, display_name=self.model_name
                )

    def _score_board(self, env: MinesweeperEnv) -> np.ndarray:
        action_mask_flat = (env.board == -1).reshape(-1).astype(np.int8)
        return self.evaluator.score_actions(env.board, action_mask_flat)

    def step_ai(self, epsilon: float = 0.0) -> dict[str, Any]:
        """Run one AI/baseline step (with optional epsilon exploration) and push snapshot."""
        eps = float(epsilon)
        if not (0.0 <= eps <= 1.0):
            raise ValueError(f"epsilon must be in [0.0, 1.0], got {epsilon}")

        self._refresh_evaluator_if_needed()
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

        self._refresh_evaluator_if_needed()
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

        self._refresh_evaluator_if_needed()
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
