"""Unit and smoke tests for v3 MinesweeperGNResNet and multi-size dense self-play trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.agent import (
    DDQNAgent,
    MinesweeperGNResNet,
    MinesweeperLNResNet,
    build_network,
    combine_safety_and_win_scores,
)
from src.env.minesweeper_env import MinesweeperEnv, encode_board
from src.evaluate import evaluate_agent, load_checkpoint_policy, main as evaluate_main
from src.train_v3 import (
    apply_random_d4_boards_and_actions,
    encode_boards_torch,
    evaluate_model_batched,
    train_v3,
)
from src.web.game_session import load_checkpoint_evaluator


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


def test_ln_resnet_true_spatial_scale_invariance_vs_blank_interior() -> None:
    """Prove LNResNet frontier predictions are invariant to surrounding blank board size."""
    torch.manual_seed(0)
    model = build_network(in_channels=12, hidden_channels=32, num_layers=2, arch="ln_resnet")
    assert isinstance(model, MinesweeperLNResNet)
    model.eval()
    # Non-zero init on residual scale & global context so both paths are exercised.
    with torch.no_grad():
        for block in model.blocks:
            block.ln2.weight.fill_(0.5)
            if block.g_fc2 is not None:
                block.g_fc2.weight.fill_(0.05)

    # Create a small revealed cluster placed far from board borders (> RF=5 cells).
    small = np.full((18, 18), -1, dtype=np.int8)
    small[8:11, 8:11] = np.array([[1, 1, 1], [1, 0, 1], [1, 2, 1]], dtype=np.int8)

    huge = np.full((42, 42), -1, dtype=np.int8)
    huge[20:23, 20:23] = small[8:11, 8:11]

    obs_small = encode_board(small, num_mines=40, include_mine_density=True)
    obs_huge = encode_board(huge, num_mines=40, include_mine_density=True)
    # Match global mine density channel to isolate pure spatial-area invariance.
    obs_small[11].fill(0.18)
    obs_huge[11].fill(0.18)

    with torch.no_grad():
        out_small = model(torch.from_numpy(obs_small).unsqueeze(0)).view(18, 18)
        out_huge = model(torch.from_numpy(obs_huge).unsqueeze(0)).view(42, 42)

    # Frontier ring around the revealed 3x3 cluster must match bit-for-bit across 18x18 vs 42x42.
    patch_small = out_small[7:12, 7:12].numpy()
    patch_huge = out_huge[19:24, 19:24].numpy()
    np.testing.assert_allclose(patch_small, patch_huge, atol=1e-4)


def test_train_v3_1_ln_resnet_multi_random_buckets_and_custom_eval_cli(tmp_path: Path) -> None:
    cfg = {
        "model": {
            "arch": "ln_resnet",
            "in_channels": 12,
            "hidden_channels": 16,
            "num_layers": 2,
        },
        "training": {
            "total_steps": 6,
            "seed": 321,
            "batch_size": 8,
            "use_amp": False,
            "lr": 1e-3,
            "lr_min": 1e-4,
            "warmup_steps": 2,
            "envs_per_bucket": 2,
            "rollout_steps_per_update": 1,
            "warmup_rollout_steps": 2,
            "num_random_buckets": 3,
            "random_resample_every": 3,
        },
        "evaluation": {
            "eval_every": 6,
            "eval_games": 3,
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
    summary = train_v3(cfg, run_name="smoke_v3_1", device="cpu")
    best_ckpt = Path(summary["best_checkpoint"])
    assert best_ckpt.is_file()
    assert "win_24x24" in summary["last_eval"]

    # Verify custom --rows/--cols/--mines CLI evaluation works on unseen board sizes (with TTA).
    results = evaluate_main(
        [
            "--agent",
            str(best_ckpt),
            "--rows",
            "12",
            "--cols",
            "20",
            "--mines",
            "42",
            "--games",
            "3",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--tta",
        ]
    )
    assert len(results) == 1
    assert results[0]["rows"] == 12
    assert results[0]["cols"] == 20
    assert results[0]["num_mines"] == 42


def test_combine_safety_and_win_scores_gating() -> None:
    # Row 0 has a 99.9% safe cell (logit 7.0) -> must bypass win_head completely.
    # Row 1 is a forced guess (two ~67% safe cells, logit 0.7) -> win_head must break tie.
    safety = torch.tensor(
        [
            [7.0, 0.7, -5.0],
            [0.7, 0.7, -5.0],
        ],
        dtype=torch.float32,
    )
    win = torch.tensor(
        [
            [-4.0, 4.0, 4.0],
            [-2.0, 2.0, 4.0],
        ],
        dtype=torch.float32,
    )
    valid = torch.tensor([[True, True, True], [True, True, True]])

    combined = combine_safety_and_win_scores(
        safety, win, valid_mask=valid, safe_threshold=0.99, win_alpha=0.35
    )
    # Row 0 unchanged -> argmax stays 0 despite lower win_logit.
    torch.testing.assert_close(combined[0], safety[0])
    assert int(combined[0].argmax()) == 0
    # Row 1 forced guess -> tie broken in favor of cell 1 (higher win_logit).
    assert int(combined[1].argmax()) == 1


def test_apply_random_d4_boards_and_actions_consistency() -> None:
    import random

    rng = random.Random(1234)
    for rows, cols in [(6, 6), (8, 12)]:
        boards = torch.arange(rows * cols, dtype=torch.int64).view(1, rows, cols).repeat(4, 1, 1)
        actions = torch.tensor([0, cols - 1, rows * cols - 1, (rows // 2) * cols + (cols // 2)])
        orig_vals = boards.view(4, -1).gather(1, actions.unsqueeze(1)).squeeze(1)
        for _ in range(12):
            tb, ta = apply_random_d4_boards_and_actions(boards.clone(), actions.clone(), rng)
            new_vals = tb.view(4, -1).gather(1, ta.unsqueeze(1)).squeeze(1)
            torch.testing.assert_close(new_vals, orig_vals)


def test_v5_dual_head_smoke_warmstart_eval_and_debugger(tmp_path: Path) -> None:
    # 1. Train a tiny single-head v3 checkpoint to test warm-starting into v5 dual_head.
    v3_cfg = {
        "model": {"arch": "gn_resnet", "in_channels": 12, "hidden_channels": 16, "num_layers": 2},
        "training": {
            "total_steps": 3,
            "seed": 11,
            "batch_size": 8,
            "use_amp": False,
            "envs_per_bucket": 2,
            "warmup_rollout_steps": 4,
            "random_resample_every": 0,
        },
        "evaluation": {"eval_every": 3, "eval_games": 2, "eval_seed": 42},
        "checkpointing": {"dir": str(tmp_path / "ckpts"), "checkpoint_every": 0},
        "logging": {"csv_dir": str(tmp_path / "logs")},
    }
    v3_summary = train_v3(v3_cfg, run_name="base_v3", device="cpu")
    v3_ckpt = Path(v3_summary["best_checkpoint"])

    # 2. Warm-start v5 dual_head from v3_ckpt with calibration-drift rollout_temp + win_head.
    v5_cfg = {
        "model": {
            "arch": "gn_resnet",
            "in_channels": 12,
            "hidden_channels": 16,
            "num_layers": 2,
            "dual_head": True,
            "safe_threshold": 0.99,
            "win_alpha": 0.35,
        },
        "training": {
            "total_steps": 6,
            "seed": 22,
            "batch_size": 8,
            "use_amp": False,
            "lr": 1e-3,
            "lr_min": 1e-4,
            "warmup_steps": 2,
            "win_loss_weight": 0.25,
            "eps_start": 0.08,
            "eps_end": 0.05,
            "rollout_temp": 0.35,
            "envs_per_bucket": 4,
            "rollout_steps_per_update": 2,
            "warmup_rollout_steps": 8,
            "num_random_buckets": 3,
            "random_resample_every": 0,
        },
        "evaluation": {"eval_every": 6, "eval_games": 3, "eval_seed": 42},
        "checkpointing": {"dir": str(tmp_path / "ckpts"), "checkpoint_every": 0},
        "logging": {"csv_dir": str(tmp_path / "logs")},
    }
    v5_summary = train_v3(v5_cfg, run_name="smoke_v5", device="cpu", init_from=v3_ckpt)
    v5_ckpt = Path(v5_summary["best_checkpoint"])
    assert v5_ckpt.is_file()

    # 3. Verify evaluate.py (Standard + TTA) and Web Debugger load v5 dual-head checkpoints cleanly.
    policy_std, meta = load_checkpoint_policy(v5_ckpt, device="cpu", tta=False)
    assert meta["objective"] == "dense_safety_bce+mc_win_head"
    res = evaluate_agent(policy_std, 9, 9, 10, num_games=3, seed=42)
    assert 0.0 <= res["win_rate"] <= 100.0

    policy_tta, _ = load_checkpoint_policy(v5_ckpt, device="cpu", tta=True)
    res_tta = evaluate_agent(policy_tta, 9, 9, 10, num_games=2, seed=42)
    assert 0.0 <= res_tta["win_rate"] <= 100.0

    evaluator = load_checkpoint_evaluator(v5_ckpt)
    env = MinesweeperEnv(rows=9, cols=9, num_mines=10, include_mine_density=True)
    _, info = env.reset(seed=7)
    action = evaluator.select_action(env.board, info["action_mask"])
    assert bool(info["action_mask"][action])


