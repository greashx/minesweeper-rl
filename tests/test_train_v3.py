"""Unit and smoke tests for v3 MinesweeperGNResNet and multi-size dense self-play trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.agent import DDQNAgent, MinesweeperGNResNet, build_network
from src.env.minesweeper_env import MinesweeperEnv, encode_board
from src.evaluate import evaluate_agent, load_checkpoint_policy
from src.train_v3 import (
    encode_boards_torch,
    evaluate_model_batched,
    train_v3,
)


def test_gn_resnet_arbitrary_board_sizes_and_batch_one() -> None:
    model = build_network(in_channels=12, hidden_channels=32, num_layers=4, arch="gn_resnet")
    assert isinstance(model, MinesweeperGNResNet)
    assert model.config == {
        "arch": "gn_resnet",
        "in_channels": 12,
        "hidden_channels": 32,
        "num_layers": 4,
    }
    model.eval()
    for rows, cols in [(6, 6), (9, 9), (16, 16), (16, 30), (12, 20), (21, 13)]:
        x1 = torch.randn(1, 12, rows, cols)
        y1 = model(x1)
        assert y1.shape == (1, rows * cols)
        assert torch.isfinite(y1).all()

        x4 = torch.randn(4, 12, rows, cols)
        y4 = model(x4)
        assert y4.shape == (4, rows * cols)


def test_encode_boards_torch_matches_numpy_encode_board() -> None:
    env = MinesweeperEnv(rows=10, cols=14, num_mines=24, include_mine_density=True)
    boards = []
    mines_list = []
    for s in range(5):
        env.reset(seed=100 + s)
        for _ in range(4):
            valid = np.flatnonzero(env.board.reshape(-1) == -1)
            if len(valid) == 0 or env.status != "playing":
                break
            env.step(int(valid[0]))
        boards.append(env.board.copy())
        mines_list.append(env.num_mines)

    expected = np.stack(
        [
            encode_board(b, num_mines=m, include_mine_density=True)
            for b, m in zip(boards, mines_list)
        ],
        axis=0,
    )
    actual = encode_boards_torch(
        torch.from_numpy(np.stack(boards, axis=0)),
        torch.tensor(mines_list, dtype=torch.float32),
    ).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_ddqn_agent_gn_resnet_tta_probability_space() -> None:
    agent = DDQNAgent(
        in_channels=12,
        hidden_channels=32,
        num_layers=2,
        arch="gn_resnet",
        device="cpu",
    )
    env = MinesweeperEnv(rows=8, cols=12, num_mines=15, include_mine_density=True)
    obs, info = env.reset(seed=7)
    obs, _, _, _, info = env.step(0)

    q_tta = agent.predict_q_values(obs, tta=True)
    assert q_tta.shape == (8 * 12,)
    assert np.all(q_tta >= 0.0) and np.all(q_tta <= 1.0)
    action = agent.select_action(obs, info["action_mask"], epsilon=0.0, tta=True)
    assert bool(info["action_mask"][action])


def test_train_v3_smoke_checkpoint_eval_parity_and_resume(tmp_path: Path) -> None:
    cfg = {
        "model": {
            "arch": "gn_resnet",
            "in_channels": 12,
            "hidden_channels": 16,
            "num_layers": 2,
        },
        "training": {
            "total_steps": 6,
            "seed": 123,
            "batch_size": 8,
            "use_amp": False,
            "lr": 1e-3,
            "lr_min": 1e-4,
            "warmup_steps": 2,
            "envs_per_bucket": 4,
            "rollout_steps_per_update": 1,
            "warmup_rollout_steps": 4,
            "random_resample_every": 3,
        },
        "evaluation": {
            "eval_every": 6,
            "eval_games": 5,
            "eval_seed": 42,
        },
        "checkpointing": {
            "dir": str(tmp_path / "ckpts"),
            "checkpoint_every": 6,
        },
        "logging": {
            "csv_dir": str(tmp_path / "logs"),
        },
    }

    summary = train_v3(cfg, run_name="smoke_v3", device="cpu")
    best_ckpt = Path(summary["best_checkpoint"])
    latest_ckpt = Path(summary["latest_checkpoint"])
    assert best_ckpt.is_file()
    assert latest_ckpt.is_file()
    assert Path(summary["csv_path"]).is_file()

    # Verify src.evaluate.load_checkpoint_policy loads v3 checkpoints seamlessly (Standard + TTA).
    policy_std, meta = load_checkpoint_policy(best_ckpt, device="cpu", tta=False)
    assert getattr(policy_std, "include_mine_density", False) is True
    assert meta["objective"] == "dense_safety_bce"

    res_std = evaluate_agent(policy_std, 9, 9, 10, num_games=5, seed=42)
    raw = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model = build_network(**raw["config"])
    model.load_state_dict(raw["model_state_dict"])
    res_batched = evaluate_model_batched(model, 9, 9, 10, num_games=5, seed=42, device=torch.device("cpu"))
    assert res_std["win_rate"] == pytest.approx(res_batched["win_rate"], abs=1e-6)

    policy_tta, _ = load_checkpoint_policy(best_ckpt, device="cpu", tta=True)
    res_tta = evaluate_agent(policy_tta, 9, 9, 10, num_games=3, seed=42)
    assert 0.0 <= res_tta["win_rate"] <= 100.0

    # Verify resume advances step cleanly.
    cfg["training"]["total_steps"] = 10
    summary2 = train_v3(cfg, run_name="smoke_v3", device="cpu", resume=latest_ckpt)
    assert Path(summary2["latest_checkpoint"]).is_file()
