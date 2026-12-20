"""v3 Multi-Size Vectorized Dense Self-Play Trainer for MinesweeperGNResNet.

Trains a single board-size-invariant GroupNorm Residual FCN (12-channel input including
global mine density) to predict calibrated per-cell safety probabilities ``P(safe | obs)``
simultaneously across canonical boards (9x9, 16x16, 16x30) and domain-randomized arbitrary
``(H, W, num_mines)`` boards.

During training only, the true mine layout provides dense binary supervision on every
unrevealed cell (higher weight on frontier cells, calibrated base-rate weight on interior
unrevealed cells). At evaluation/inference, the model receives only the legal 12-channel
observation and saves checkpoints 100% compatible with ``DDQNAgent``, ``src/evaluate.py``
(including ``--tta``), and the web debugger.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import csv
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.agent.ddqn_agent import INVALID_ACTION_VALUE, resolve_device
from src.agent.network import build_network
from src.env.minesweeper_env import MinesweeperEnv

EVAL_BOARDS_DEFAULT: tuple[tuple[str, int, int, int], ...] = (
    ("9x9", 9, 9, 10),
    ("16x16", 16, 16, 40),
    ("16x30", 16, 30, 99),
    ("12x20", 12, 20, 42),   # Unseen rectangular arbitrary-board benchmark (17.5%)
    ("24x24", 24, 24, 115),  # Unseen large square benchmark (20.0%, 576 cells)
)

CSV_COLUMNS: tuple[str, ...] = (
    "step",
    "total_env_steps",
    "lr",
    "eps",
    "train_loss",
    "frontier_bce",
    "top1_safe_acc",
    "win_9x9",
    "win_16x16",
    "win_16x30",
    "win_12x20",
    "win_24x24",
    "safe_16x30",
    "composite_score",
    "elapsed_sec",
)


def encode_boards_torch(
    boards: torch.Tensor,
    num_mines: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch equivalent of ``encode_board(..., include_mine_density=True)``.

    Args:
        boards: ``(B, H, W)`` int8/int64 tensor with ``-1`` hidden and ``0..8`` clues.
        num_mines: ``(B,)`` tensor of total mines per board.

    Returns:
        ``(B, 12, H, W)`` float32 observation tensor on ``boards.device``.
    """
    if boards.ndim != 3:
        raise ValueError(f"Expected 3D boards (B, H, W), got {tuple(boards.shape)}")
    bsz, rows, cols = boards.shape
    device = boards.device

    obs = torch.zeros((bsz, 12, rows, cols), dtype=torch.float32, device=device)
    hidden = boards == -1
    obs[:, 0] = hidden.float()
    for clue in range(9):
        obs[:, clue + 1] = (boards == clue).float()

    revealed = (boards >= 0).float().unsqueeze(1)
    has_rev_nbr = F.max_pool2d(revealed, kernel_size=3, stride=1, padding=1).squeeze(1) > 0.5
    obs[:, 10] = (hidden & has_rev_nbr).float()

    unrevealed = hidden.sum(dim=(-2, -1)).clamp_min(1).float()
    mines_f = num_mines.to(device=device, dtype=torch.float32)
    density = (mines_f / unrevealed).clamp(0.0, 1.0)
    obs[:, 11] = density.view(bsz, 1, 1).expand(bsz, rows, cols)
    return obs


def apply_random_d4_batch(
    boards: torch.Tensor,
    mines: torch.Tensor,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a random D4 dihedral symmetry to ``(B, H, W)`` boards and mine masks."""
    rows, cols = int(boards.shape[-2]), int(boards.shape[-1])
    k = rng.choice((0, 1, 2, 3) if rows == cols else (0, 2))
    flip = rng.random() < 0.5
    if k != 0:
        boards = torch.rot90(boards, k=k, dims=(-2, -1))
        mines = torch.rot90(mines, k=k, dims=(-2, -1))
    if flip:
        boards = torch.flip(boards, dims=(-1,))
        mines = torch.flip(mines, dims=(-1,))
    return boards.contiguous(), mines.contiguous()


def apply_random_d4_boards_and_actions(
    boards: torch.Tensor,
    actions: torch.Tensor,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a random D4 dihedral symmetry jointly to ``(B, H, W)`` boards and flat action indices."""
    rows, cols = int(boards.shape[-2]), int(boards.shape[-1])
    k = rng.choice((0, 1, 2, 3) if rows == cols else (0, 2))
    flip = rng.random() < 0.5

    r = torch.div(actions, cols, rounding_mode="floor")
    c = actions % cols
    cur_h, cur_w = rows, cols

    if k != 0:
        boards = torch.rot90(boards, k=k, dims=(-2, -1))
        for _ in range(k):
            # Counter-clockwise 90-degree rotation matching torch.rot90(..., k=1, dims=(-2, -1)):
            # (r, c) -> (cur_w - 1 - c, r), new dims = (cur_w, cur_h).
            r, c = cur_w - 1 - c, r
            cur_h, cur_w = cur_w, cur_h

    if flip:
        boards = torch.flip(boards, dims=(-1,))
        c = cur_w - 1 - c

    new_actions = r * cur_w + c
    return boards.contiguous(), new_actions


def compute_weighted_safety_loss(
    logits: torch.Tensor,
    boards: torch.Tensor,
    mines: torch.Tensor,
    frontier_mask: torch.Tensor,
    *,
    frontier_weight: float = 1.0,
    interior_weight: float = 0.15,
) -> tuple[torch.Tensor, float, float]:
    """Compute strictly proper weighted BCE loss over unrevealed cells.

    Weighting depends purely on the visible observation (frontier vs interior), preserving
    exact Bayesian posterior calibration ``sigmoid(logit) == P(safe | obs)``.
    """
    bsz, rows, cols = boards.shape
    logits_2d = logits.float().view(bsz, rows, cols)
    unrevealed = boards == -1
    frontier = frontier_mask > 0.5
    interior = unrevealed & (~frontier)

    y_safe = (~mines).float()
    weights = frontier.float() * float(frontier_weight) + interior.float() * float(interior_weight)

    bce_map = F.binary_cross_entropy_with_logits(logits_2d, y_safe, reduction="none")
    total_w = weights.sum().clamp_min(1.0)
    loss = (bce_map * weights).sum() / total_w

    with torch.no_grad():
        f_count = frontier.sum()
        frontier_bce = (
            float((bce_map * frontier.float()).sum().item() / float(f_count.item()))
            if int(f_count.item()) > 0
            else float(loss.item())
        )
        masked_logits = logits_2d.masked_fill(~unrevealed, INVALID_ACTION_VALUE).reshape(bsz, -1)
        best_idx = masked_logits.argmax(dim=1)
        safe_flat = (~mines).reshape(bsz, -1)
        top1_safe = safe_flat.gather(1, best_idx.unsqueeze(1)).float().mean().item()

    return loss, frontier_bce, float(top1_safe)


class BoardBucket:
    """Vectorized pool of uniform-shape Minesweeper environments + compact ring buffer."""

    def __init__(
        self,
        name: str,
        rows: int,
        cols: int,
        num_mines: int,
        *,
        num_envs: int,
        capacity: int,
        seed: int,
        is_random: bool = False,
        min_rows: int = 6,
        max_rows: int = 22,
        min_cols: int = 6,
        max_cols: int = 30,
        min_density: float = 0.10,
        max_density: float = 0.22,
        track_win_outcomes: bool = False,
    ) -> None:
        self.name = str(name)
        self.num_envs = int(num_envs)
        self.capacity = int(capacity)
        self.is_random = bool(is_random)
        self.min_rows = int(min_rows)
        self.max_rows = int(max_rows)
        self.min_cols = int(min_cols)
        self.max_cols = int(max_cols)
        self.min_density = float(min_density)
        self.max_density = float(max_density)
        self.track_win_outcomes = bool(track_win_outcomes)
        self._rng = np.random.default_rng(seed)
        self._ep_seed_counter = int(seed * 1000)

        self.rows = int(rows)
        self.cols = int(cols)
        self.num_mines = int(num_mines)
        self.envs: list[MinesweeperEnv] = []
        self.boards_buf = np.empty((0, 0, 0), dtype=np.int8)
        self.mines_buf = np.empty((0, 0, 0), dtype=np.bool_)
        self.num_mines_buf = np.empty((0,), dtype=np.int16)
        self.size = 0
        self.ptr = 0
        self.win_boards_buf = np.empty((0, 0, 0), dtype=np.int8)
        self.win_actions_buf = np.empty((0,), dtype=np.int32)
        self.win_outcomes_buf = np.empty((0,), dtype=np.float32)
        self.win_num_mines_buf = np.empty((0,), dtype=np.int16)
        self.win_size = 0
        self.win_ptr = 0
        self._ep_trajectories: list[list[tuple[np.ndarray, int]]] = []
        self.total_env_steps = 0

        self._reset_geometry(self.rows, self.cols, self.num_mines)

    def _next_seed(self) -> int:
        self._ep_seed_counter += 1
        return self._ep_seed_counter

    def _reset_geometry(self, rows: int, cols: int, num_mines: int) -> None:
        self.rows = int(rows)
        self.cols = int(cols)
        self.num_mines = int(num_mines)
        self.envs = [
            MinesweeperEnv(
                rows=self.rows,
                cols=self.cols,
                num_mines=self.num_mines,
                include_mine_density=True,
            )
            for _ in range(self.num_envs)
        ]
        for env in self.envs:
            env.reset(seed=self._next_seed())
        self.boards_buf = np.empty((self.capacity, self.rows, self.cols), dtype=np.int8)
        self.mines_buf = np.empty((self.capacity, self.rows, self.cols), dtype=np.bool_)
        self.num_mines_buf = np.empty((self.capacity,), dtype=np.int16)
        self.size = 0
        self.ptr = 0
        self._ep_trajectories = [[] for _ in range(self.num_envs)]
        if self.track_win_outcomes:
            self.win_boards_buf = np.empty((self.capacity, self.rows, self.cols), dtype=np.int8)
            self.win_actions_buf = np.empty((self.capacity,), dtype=np.int32)
            self.win_outcomes_buf = np.empty((self.capacity,), dtype=np.float32)
            self.win_num_mines_buf = np.empty((self.capacity,), dtype=np.int16)
            self.win_size = 0
            self.win_ptr = 0

    def resample_random_geometry(self) -> tuple[int, int, int]:
        """Re-sample a fresh arbitrary ``(H, W, num_mines)`` geometry for random buckets."""
        rows = int(self._rng.integers(self.min_rows, self.max_rows + 1))
        cols = int(self._rng.integers(self.min_cols, self.max_cols + 1))
        density = float(self._rng.uniform(self.min_density, self.max_density))
        max_safe_mines = max(1, rows * cols - 10)
        num_mines = int(np.clip(round(density * rows * cols), 1, max_safe_mines))
        self._reset_geometry(rows, cols, num_mines)
        return rows, cols, num_mines

    def _push(self, board: np.ndarray, mines: np.ndarray, num_mines: int) -> None:
        self.boards_buf[self.ptr] = board
        self.mines_buf[self.ptr] = mines
        self.num_mines_buf[self.ptr] = num_mines
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def _push_win_outcome(
        self,
        board: np.ndarray,
        action: int,
        outcome: float,
        num_mines: int,
    ) -> None:
        self.win_boards_buf[self.win_ptr] = board
        self.win_actions_buf[self.win_ptr] = action
        self.win_outcomes_buf[self.win_ptr] = outcome
        self.win_num_mines_buf[self.win_ptr] = num_mines
        self.win_ptr = (self.win_ptr + 1) % self.capacity
        if self.win_size < self.capacity:
            self.win_size += 1

    def collect_steps(
        self,
        model: nn.Module,
        device: torch.device,
        *,
        num_steps: int,
        epsilon: float,
        amp_dtype: torch.dtype | None,
        rollout_temp: float = 0.0,
    ) -> int:
        """Advance all ``num_envs`` parallel games by ``num_steps`` and record states."""
        recorded = 0
        num_cells = self.rows * self.cols
        mines_vec = torch.full((self.num_envs,), self.num_mines, dtype=torch.float32, device=device)

        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                for _ in range(num_steps):
                    # First-click fresh environments immediately so mines are placed.
                    for idx, env in enumerate(self.envs):
                        if not env.mines_placed:
                            self._ep_trajectories[idx].clear()
                            first_action = int(self._rng.integers(0, num_cells))
                            _, _, term, trunc, _ = env.step(first_action)
                            self.total_env_steps += 1
                            if term or trunc:
                                env.reset(seed=self._next_seed())
                                first_action = int(self._rng.integers(0, num_cells))
                                env.step(first_action)
                                self.total_env_steps += 1

                    # Record current live post-first-click states before acting.
                    boards_np = np.stack([env.board for env in self.envs], axis=0)
                    for idx, env in enumerate(self.envs):
                        if env.mines_placed and env.status == "playing":
                            self._push(env.board, env.mines, env.num_mines)
                            recorded += 1

                    # Batched GPU inference for all parallel envs in this bucket.
                    boards_t = torch.from_numpy(boards_np).to(device=device)
                    obs_t = encode_boards_torch(boards_t, mines_vec)
                    ctx = (
                        torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                        if amp_dtype is not None
                        else nullcontext()
                    )
                    with ctx:
                        logits = model(obs_t).float()

                    valid = (boards_t == -1).view(self.num_envs, num_cells)
                    masked = logits.masked_fill(~valid, INVALID_ACTION_VALUE)
                    # Top-4 candidates for safe near-greedy exploration.
                    k_top = min(4, num_cells)
                    top_vals, top_idx = torch.topk(masked, k=k_top, dim=1)
                    top_idx_np = top_idx.cpu().numpy()
                    top_vals_np = top_vals.cpu().numpy()

                    for idx, env in enumerate(self.envs):
                        if epsilon > 0.0 and float(self._rng.random()) < epsilon:
                            valid_pairs = [
                                (int(top_idx_np[idx, j]), float(top_vals_np[idx, j]))
                                for j in range(k_top)
                                if top_vals_np[idx, j] > INVALID_ACTION_VALUE * 0.5
                            ]
                            if not valid_pairs:
                                action = int(top_idx_np[idx, 0])
                            elif rollout_temp > 0.0 and len(valid_pairs) > 1:
                                vals = np.array([v for _, v in valid_pairs], dtype=np.float64)
                                scaled = (vals - vals.max()) / max(float(rollout_temp), 1e-4)
                                probs = np.exp(np.clip(scaled, -40.0, 0.0))
                                probs = probs / probs.sum()
                                pick = int(self._rng.choice(len(valid_pairs), p=probs))
                                action = valid_pairs[pick][0]
                            else:
                                pick = int(self._rng.integers(0, len(valid_pairs)))
                                action = valid_pairs[pick][0]
                        else:
                            action = int(top_idx_np[idx, 0])

                        if self.track_win_outcomes and env.mines_placed and env.status == "playing":
                            self._ep_trajectories[idx].append((env.board.copy(), action))

                        _, _, term, trunc, _ = env.step(action)
                        self.total_env_steps += 1
                        if term or trunc:
                            if self.track_win_outcomes and self._ep_trajectories[idx]:
                                outcome = 1.0 if env.status == "won" else 0.0
                                for step_board, step_action in self._ep_trajectories[idx]:
                                    self._push_win_outcome(
                                        step_board,
                                        step_action,
                                        outcome,
                                        env.num_mines,
                                    )
                                self._ep_trajectories[idx].clear()
                            env.reset(seed=self._next_seed())
        finally:
            if was_training:
                model.train()

        return recorded

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of ``(boards, mines, num_mines)`` tensors on ``device``."""
        if self.size < 1:
            raise RuntimeError(f"Bucket {self.name!r} buffer is empty")
        indices = self._rng.integers(0, self.size, size=batch_size)
        boards = torch.from_numpy(self.boards_buf[indices]).to(device=device)
        mines = torch.from_numpy(self.mines_buf[indices]).to(device=device)
        num_mines = torch.from_numpy(self.num_mines_buf[indices]).to(device=device, dtype=torch.float32)
        return boards, mines, num_mines

    def sample_win_batch(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of ``(boards, actions, outcomes, num_mines)`` for v5 win-head training."""
        if self.win_size < 1:
            raise RuntimeError(f"Bucket {self.name!r} win-outcome buffer is empty")
        indices = self._rng.integers(0, self.win_size, size=batch_size)
        boards = torch.from_numpy(self.win_boards_buf[indices]).to(device=device)
        actions = torch.from_numpy(self.win_actions_buf[indices]).to(device=device, dtype=torch.long)
        outcomes = torch.from_numpy(self.win_outcomes_buf[indices]).to(device=device, dtype=torch.float32)
        num_mines = torch.from_numpy(self.win_num_mines_buf[indices]).to(device=device, dtype=torch.float32)
        return boards, actions, outcomes, num_mines


@torch.no_grad()
def evaluate_model_batched(
    model: nn.Module,
    rows: int,
    cols: int,
    num_mines: int,
    *,
    num_games: int = 200,
    seed: int = 42,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Run deterministic fixed-seed greedy evaluation in one parallel GPU batch."""
    envs = [
        MinesweeperEnv(rows=rows, cols=cols, num_mines=num_mines, include_mine_density=True)
        for _ in range(num_games)
    ]
    for i, env in enumerate(envs):
        env.reset(seed=seed + i)

    active = list(range(num_games))
    max_steps = rows * cols * 2
    num_cells = rows * cols

    was_training = model.training
    model.eval()
    try:
        step = 0
        while active and step < max_steps:
            boards_np = np.stack([envs[i].board for i in active], axis=0)
            boards_t = torch.from_numpy(boards_np).to(device=device)
            mines_vec = torch.full((len(active),), num_mines, dtype=torch.float32, device=device)
            obs_t = encode_boards_torch(boards_t, mines_vec)

            ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                logits = model(obs_t).float()

            valid = (boards_t == -1).view(len(active), num_cells)
            masked = logits.masked_fill(~valid, INVALID_ACTION_VALUE)
            actions = masked.argmax(dim=1).cpu().numpy()

            next_active: list[int] = []
            for idx_in_batch, env_idx in enumerate(active):
                _, _, term, trunc, _ = envs[env_idx].step(int(actions[idx_in_batch]))
                if not (term or trunc):
                    next_active.append(env_idx)
            active = next_active
            step += 1
    finally:
        if was_training:
            model.train()

    wins = sum(1 for env in envs if env.status == "won")
    safe_pcts = [100.0 * float(env.safe_cleared) / float(max(1, env.safe_total)) for env in envs]
    return {
        "win_rate": 100.0 * float(wins) / float(num_games),
        "mean_safe_cleared_pct": float(np.mean(safe_pcts)),
        "wins": float(wins),
    }


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float, step: int) -> None:
    eff_decay = min(float(decay), float(1 + step) / float(10 + step))
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(eff_decay).add_(p.data, alpha=1.0 - eff_decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)


def _save_v3_checkpoint(
    path: Path,
    model: nn.Module,
    ema_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    step: int,
    best_score: float,
    metadata: dict[str, Any],
    use_ema_as_model: bool = False,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    primary_state = ema_model.state_dict() if use_ema_as_model else model.state_dict()
    payload: dict[str, Any] = {
        "model_state_dict": primary_state,
        "target_state_dict": primary_state,
        "ema_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": model.config,
        "update_steps": int(step),
        "best_score": float(best_score),
        "metadata": dict(metadata),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    return path


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def train_v3(
    config: dict[str, Any],
    *,
    run_name: str = "v3_gn_resnet_universal",
    device: str = "auto",
    resume: str | Path | None = None,
    init_from: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    total_steps_override: int | None = None,
    eval_every_override: int | None = None,
    eval_games_override: int | None = None,
) -> dict[str, Any]:
    """Run v3 multi-size dense self-play training and return final summary metrics."""
    if resume is not None and init_from is not None:
        raise ValueError("Cannot specify both resume and init_from")

    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    eval_cfg = config.get("evaluation", {})
    ckpt_cfg = config.get("checkpointing", {})
    log_cfg = config.get("logging", {})

    seed = int(train_cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = resolve_device(device)
    use_amp = bool(train_cfg.get("use_amp", True)) and dev.type == "cuda"
    amp_dtype: torch.dtype | None = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if use_amp
        else None
    )
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None

    arch = str(model_cfg.get("arch", "gn_resnet"))
    in_channels = int(model_cfg.get("in_channels", 12))
    hidden_channels = int(model_cfg.get("hidden_channels", 128))
    num_layers = int(model_cfg.get("num_layers", 6))
    dual_head = bool(model_cfg.get("dual_head", False))
    safe_threshold = float(model_cfg.get("safe_threshold", 0.99))
    win_alpha = float(model_cfg.get("win_alpha", 0.35))

    model = build_network(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        arch=arch,
        dual_head=dual_head,
        safe_threshold=safe_threshold,
        win_alpha=win_alpha,
    ).to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    total_steps = int(
        total_steps_override if total_steps_override is not None else train_cfg.get("total_steps", 60000)
    )
    batch_size = int(train_cfg.get("batch_size", 64))
    lr = float(train_cfg.get("lr", 1.0e-3))
    lr_min = float(train_cfg.get("lr_min", 2.0e-5))
    warmup_steps = int(train_cfg.get("warmup_steps", 500))
    weight_decay = float(train_cfg.get("weight_decay", 1.0e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    ema_decay = float(train_cfg.get("ema_decay", 0.999))
    frontier_weight = float(train_cfg.get("frontier_weight", 1.0))
    interior_weight = float(train_cfg.get("interior_weight", 0.15))
    win_loss_weight = float(train_cfg.get("win_loss_weight", 0.25))
    eps_start = float(train_cfg.get("eps_start", 0.08))
    eps_end = float(train_cfg.get("eps_end", 0.05))
    rollout_temp = float(train_cfg.get("rollout_temp", 0.0))
    envs_per_bucket = int(train_cfg.get("envs_per_bucket", 16))
    rollout_steps_per_update = int(train_cfg.get("rollout_steps_per_update", 1))
    warmup_rollout_steps = int(train_cfg.get("warmup_rollout_steps", 32))
    random_resample_every = int(train_cfg.get("random_resample_every", 200))

    eval_every = int(
        eval_every_override if eval_every_override is not None else eval_cfg.get("eval_every", 2000)
    )
    eval_games = int(
        eval_games_override if eval_games_override is not None else eval_cfg.get("eval_games", 200)
    )
    eval_seed = int(eval_cfg.get("eval_seed", 42))

    ckpt_root = Path(checkpoint_dir if checkpoint_dir is not None else ckpt_cfg.get("dir", "checkpoints"))
    ckpt_every = int(ckpt_cfg.get("checkpoint_every", 10000))
    log_root = Path(log_dir if log_dir is not None else log_cfg.get("csv_dir", "logs"))
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return max(0.05, float(step_idx + 1) / float(warmup_steps))
        denom = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = lr_min / max(lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_step = 0
    best_score = -1.0
    if init_from is not None:
        raw = torch.load(Path(init_from), map_location=dev, weights_only=False)
        if dual_head:
            missing, unexpected = model.load_state_dict(raw["model_state_dict"], strict=False)
            non_win_missing = [k for k in missing if not k.startswith("win_head.")]
            if non_win_missing or unexpected:
                raise RuntimeError(
                    f"Incompatible init_from checkpoint {init_from}: "
                    f"missing={non_win_missing}, unexpected={unexpected}"
                )
            ema_model.load_state_dict(
                raw.get("ema_state_dict", raw["model_state_dict"]),
                strict=False,
            )
            if missing:
                print(
                    f"[{run_name}] Warm-started trunk + safety head from {init_from} "
                    f"(fresh win_head initialized neutral)",
                    flush=True,
                )
            else:
                print(f"[{run_name}] Warm-started dual-head weights from {init_from}", flush=True)
        else:
            model.load_state_dict(raw["model_state_dict"])
            ema_model.load_state_dict(raw.get("ema_state_dict", raw["model_state_dict"]))
            print(f"[{run_name}] Warm-started weights from {init_from}", flush=True)
    elif resume is not None:
        raw = torch.load(Path(resume), map_location=dev, weights_only=False)
        model.load_state_dict(raw["model_state_dict"])
        ema_model.load_state_dict(raw.get("ema_state_dict", raw["model_state_dict"]))
        if "optimizer_state_dict" in raw:
            optimizer.load_state_dict(raw["optimizer_state_dict"])
        if "scheduler_state_dict" in raw:
            scheduler.load_state_dict(raw["scheduler_state_dict"])
        start_step = int(raw.get("update_steps", 0))
        best_score = float(raw.get("best_score", -1.0))
        print(
            f"[{run_name}] Resumed from {resume} at step {start_step} (best_score={best_score:.2f})",
            flush=True,
        )

    # Multi-size parallel buckets: canonical anchors (9x9, 16x16, 16x30) + 1 or 3 staggered random buckets.
    num_random_buckets = int(train_cfg.get("num_random_buckets", 1))
    buf_scale = max(0.25, float(train_cfg.get("buffer_scale", 1.0)))
    cap_9 = int(round(40000 * buf_scale))
    cap_16 = int(round(50000 * buf_scale))
    cap_30 = int(round(60000 * buf_scale))
    cap_rand = int(round(6000 * buf_scale))

    buckets: list[BoardBucket] = [
        BoardBucket(
            "9x9", 9, 9, 10,
            num_envs=envs_per_bucket, capacity=cap_9, seed=seed + 1,
            track_win_outcomes=dual_head,
        ),
        BoardBucket(
            "16x16", 16, 16, 40,
            num_envs=envs_per_bucket, capacity=cap_16, seed=seed + 2,
            track_win_outcomes=dual_head,
        ),
        BoardBucket(
            "16x30", 16, 30, 99,
            num_envs=envs_per_bucket, capacity=cap_30, seed=seed + 3,
            track_win_outcomes=dual_head,
        ),
    ]
    if num_random_buckets <= 1:
        buckets.append(
            BoardBucket(
                "random",
                12,
                18,
                36,
                num_envs=envs_per_bucket,
                capacity=cap_rand,
                seed=seed + 4,
                is_random=True,
                min_rows=int(train_cfg.get("rand_min_rows", 6)),
                max_rows=int(train_cfg.get("rand_max_rows", 22)),
                min_cols=int(train_cfg.get("rand_min_cols", 6)),
                max_cols=int(train_cfg.get("rand_max_cols", 30)),
                min_density=float(train_cfg.get("rand_min_density", 0.10)),
                max_density=float(train_cfg.get("rand_max_density", 0.22)),
                track_win_outcomes=dual_head,
            )
        )
        default_weights = [0.15, 0.25, 0.35, 0.25]
    else:
        random_specs = [
            ("rand_small", 8, 12, 16, 5, 16, 5, 20, 0.08, 0.24),
            ("rand_large", 20, 24, 96, 14, 28, 14, 32, 0.10, 0.24),
            ("rand_wide", 10, 26, 46, 6, 26, 6, 36, 0.08, 0.25),
        ]
        for r_idx in range(num_random_buckets):
            spec = random_specs[r_idx % len(random_specs)]
            b_name, r0, c0, m0, r_lo, r_hi, c_lo, c_hi, d_lo, d_hi = spec
            buckets.append(
                BoardBucket(
                    b_name if r_idx < len(random_specs) else f"{b_name}_{r_idx}",
                    r0,
                    c0,
                    m0,
                    num_envs=envs_per_bucket,
                    capacity=cap_rand,
                    seed=seed + 4 + r_idx,
                    is_random=True,
                    min_rows=r_lo,
                    max_rows=r_hi,
                    min_cols=c_lo,
                    max_cols=c_hi,
                    min_density=d_lo,
                    max_density=d_hi,
                    track_win_outcomes=dual_head,
                )
            )
        default_weights = [0.10, 0.20, 0.25] + [0.45 / num_random_buckets] * num_random_buckets

    raw_weights = train_cfg.get("bucket_weights", default_weights)
    if len(raw_weights) != len(buckets):
        raw_weights = default_weights
    bucket_weights = np.array(raw_weights, dtype=np.float64)
    bucket_weights = bucket_weights / bucket_weights.sum()
    random_buckets = [b for b in buckets if b.is_random]

    # Initial buffer fill so every bucket has diverse post-first-click states.
    print(
        f"[{run_name}] Device={dev} | AMP={amp_dtype} | Arch={arch} "
        f"(C={hidden_channels}, L={num_layers}, params={sum(p.numel() for p in model.parameters()):,})",
        flush=True,
    )
    for b in buckets:
        b.collect_steps(
            ema_model,
            dev,
            num_steps=warmup_rollout_steps,
            epsilon=eps_start,
            amp_dtype=amp_dtype,
            rollout_temp=rollout_temp,
        )
    print(
        f"[{run_name}] Initial multi-size buffers populated: "
        + ", ".join(f"{b.name}={b.size}" for b in buckets),
        flush=True,
    )

    csv_path = log_root / f"{run_name}.csv"
    write_header = not (resume is not None and csv_path.exists() and csv_path.stat().st_size > 0)
    csv_fh = csv_path.open("a", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_fh)
    if write_header:
        csv_writer.writerow(CSV_COLUMNS)
        csv_fh.flush()

    py_rng = random.Random(seed + 999)
    np_rng = np.random.default_rng(seed + 1001)
    start_time = time.perf_counter()

    loss_acc = 0.0
    fbce_acc = 0.0
    acc_acc = 0.0
    log_count = 0
    last_eval_metrics: dict[str, float] = {}

    try:
        for step in range(start_step + 1, total_steps + 1):
            progress = float(step) / float(max(1, total_steps))
            eps = eps_start + (eps_end - eps_start) * min(1.0, progress)

            # Periodically re-sample domain-randomized arbitrary-board buckets on a staggered cadence.
            if random_resample_every > 0 and random_buckets:
                stagger = max(1, random_resample_every // len(random_buckets))
                for r_idx, rand_bucket in enumerate(random_buckets):
                    if (step + r_idx * stagger) % random_resample_every == 0:
                        rand_bucket.resample_random_geometry()
                        rand_bucket.collect_steps(
                            ema_model,
                            dev,
                            num_steps=max(8, warmup_rollout_steps // 2),
                            epsilon=eps,
                            amp_dtype=amp_dtype,
                            rollout_temp=rollout_temp,
                        )

            # Collect fresh on-policy states across all buckets in parallel batches.
            if rollout_steps_per_update > 0:
                for b in buckets:
                    b.collect_steps(
                        ema_model,
                        dev,
                        num_steps=rollout_steps_per_update,
                        epsilon=eps,
                        amp_dtype=amp_dtype,
                        rollout_temp=rollout_temp,
                    )

            # Sample one bucket according to curriculum weights and apply random D4 symmetry.
            bucket_idx = int(np_rng.choice(len(buckets), p=bucket_weights))
            bucket = buckets[bucket_idx]
            boards_t, mines_t, num_mines_t = bucket.sample_batch(batch_size, dev)
            boards_t, mines_t = apply_random_d4_batch(boards_t, mines_t, py_rng)
            obs_t = encode_boards_torch(boards_t, num_mines_t)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            ctx = (
                torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else nullcontext()
            )
            with ctx:
                if dual_head and hasattr(model, "forward_heads"):
                    safety_logits, _ = model.forward_heads(obs_t)
                else:
                    safety_logits = model(obs_t)
            loss, frontier_bce, top1_safe = compute_weighted_safety_loss(
                safety_logits,
                boards_t,
                mines_t,
                obs_t[:, 10],
                frontier_weight=frontier_weight,
                interior_weight=interior_weight,
            )
            if dual_head and win_loss_weight > 0.0 and bucket.win_size >= 1:
                w_boards, w_actions, w_outcomes, w_mines = bucket.sample_win_batch(batch_size, dev)
                w_boards, w_actions = apply_random_d4_boards_and_actions(w_boards, w_actions, py_rng)
                w_obs = encode_boards_torch(w_boards, w_mines)
                with ctx:
                    _, pred_win_logits = model.forward_heads(w_obs)
                if pred_win_logits is not None:
                    taken_win_logits = pred_win_logits.float().gather(1, w_actions.unsqueeze(1)).squeeze(1)
                    win_bce = F.binary_cross_entropy_with_logits(taken_win_logits, w_outcomes)
                    loss = loss + float(win_loss_weight) * win_bce

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()

            scheduler.step()
            _update_ema(ema_model, model, ema_decay, step)

            loss_acc += float(loss.item())
            fbce_acc += frontier_bce
            acc_acc += top1_safe
            log_count += 1

            should_eval = (eval_every > 0 and step % eval_every == 0) or (step == total_steps)
            if should_eval:
                avg_loss = loss_acc / max(1, log_count)
                avg_fbce = fbce_acc / max(1, log_count)
                avg_acc = 100.0 * acc_acc / max(1, log_count)
                loss_acc = fbce_acc = acc_acc = 0.0
                log_count = 0

                eval_res: dict[str, dict[str, float]] = {}
                for b_name, r, c, m in EVAL_BOARDS_DEFAULT:
                    eval_res[b_name] = evaluate_model_batched(
                        ema_model,
                        r,
                        c,
                        m,
                        num_games=eval_games,
                        seed=eval_seed,
                        device=dev,
                        amp_dtype=amp_dtype,
                    )

                w9 = eval_res["9x9"]["win_rate"]
                w16 = eval_res["16x16"]["win_rate"]
                w30 = eval_res["16x30"]["win_rate"]
                w12 = eval_res["12x20"]["win_rate"]
                w24 = eval_res["24x24"]["win_rate"]
                s30 = eval_res["16x30"]["mean_safe_cleared_pct"]
                composite = 0.15 * w9 + 0.25 * w16 + 0.30 * w30 + 0.15 * w12 + 0.15 * w24

                cur_lr = float(optimizer.param_groups[0]["lr"])
                elapsed = time.perf_counter() - start_time
                total_env_steps = sum(b.total_env_steps for b in buckets)

                csv_writer.writerow(
                    [
                        step,
                        total_env_steps,
                        f"{cur_lr:.7g}",
                        f"{eps:.5f}",
                        f"{avg_loss:.6f}",
                        f"{avg_fbce:.6f}",
                        f"{avg_acc:.3f}",
                        f"{w9:.2f}",
                        f"{w16:.2f}",
                        f"{w30:.2f}",
                        f"{w12:.2f}",
                        f"{w24:.2f}",
                        f"{s30:.2f}",
                        f"{composite:.3f}",
                        f"{elapsed:.2f}",
                    ]
                )
                csv_fh.flush()

                last_eval_metrics = {
                    "win_9x9": w9,
                    "win_16x16": w16,
                    "win_16x30": w30,
                    "win_12x20": w12,
                    "win_24x24": w24,
                    "safe_16x30": s30,
                    "composite_score": composite,
                    "train_loss": avg_loss,
                    "frontier_bce": avg_fbce,
                    "top1_safe_acc": avg_acc,
                }

                meta = {
                    "run_name": run_name,
                    "step": step,
                    "total_env_steps": total_env_steps,
                    "eval_metrics": last_eval_metrics,
                    "objective": "dense_safety_bce+mc_win_head" if dual_head else "dense_safety_bce",
                }

                marker = ""
                if composite > best_score:
                    best_score = composite
                    _save_v3_checkpoint(
                        ckpt_root / f"{run_name}_best.pt",
                        model,
                        ema_model,
                        optimizer,
                        scheduler,
                        step=step,
                        best_score=best_score,
                        metadata=meta,
                        use_ema_as_model=True,
                    )
                    marker = " *BEST*"

                _save_v3_checkpoint(
                    ckpt_root / f"{run_name}_latest.pt",
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                    step=step,
                    best_score=best_score,
                    metadata=meta,
                    use_ema_as_model=False,
                )

                print(
                    f"[{run_name}] Step {step}/{total_steps} | EnvSteps {total_env_steps} | "
                    f"LR {cur_lr:.2e} | Loss {avg_loss:.4f} | FBCE {avg_fbce:.4f} | "
                    f"Top1Safe {avg_acc:.2f}% | 9x9 {w9:.1f}% | 16x16 {w16:.1f}% | "
                    f"16x30 {w30:.1f}% (Safe {s30:.1f}%) | 12x20 {w12:.1f}% | "
                    f"24x24 {w24:.1f}% | Score {composite:.2f} | {elapsed:.1f}s{marker}",
                    flush=True,
                )

            if ckpt_every > 0 and step % ckpt_every == 0:
                _save_v3_checkpoint(
                    ckpt_root / f"{run_name}_step_{step:06d}.pt",
                    model,
                    ema_model,
                    optimizer,
                    scheduler,
                    step=step,
                    best_score=best_score,
                    metadata={
                        "run_name": run_name,
                        "step": step,
                        "eval_metrics": last_eval_metrics,
                    },
                    use_ema_as_model=False,
                )
    finally:
        csv_fh.close()

    return {
        "run_name": run_name,
        "best_score": best_score,
        "best_checkpoint": str(ckpt_root / f"{run_name}_best.pt"),
        "latest_checkpoint": str(ckpt_root / f"{run_name}_latest.pt"),
        "csv_path": str(csv_path),
        "last_eval": last_eval_metrics,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train v3 Universal MinesweeperGNResNet.")
    parser.add_argument("--config", type=str, required=True, help="Path to v3 YAML config.")
    parser.add_argument("--run-name", type=str, default="v3_gn_resnet_universal")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-games", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    summary = train_v3(
        cfg,
        run_name=args.run_name,
        device=args.device,
        resume=args.resume,
        init_from=args.init_from,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        total_steps_override=args.total_steps,
        eval_every_override=args.eval_every,
        eval_games_override=args.eval_games,
    )
    print(f"Training complete! Best checkpoint: {summary['best_checkpoint']} (score={summary['best_score']:.2f})", flush=True)


if __name__ == "__main__":
    main()
