"""Unit tests for MinesweeperFCN, D4 ReplayBuffer, and Masked DDQNAgent."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.agent import (
    DDQNAgent,
    MinesweeperFCN,
    ReplayBuffer,
    apply_d4_board,
    encode_boards_batch,
    transform_d4_action,
)
from src.env import MinesweeperEnv, encode_board
from src.evaluate import (
    BOARD_ORDER,
    evaluate_agent,
    format_zero_shot_table,
    load_checkpoint_agent,
    run_zero_shot_suite,
)


class _RevealedCellPerturber(nn.Module):
    """Test wrapper injecting +1e6 onto revealed next-state cells during no_grad eval."""

    def __init__(self, inner: nn.Module, invalid_mask: torch.Tensor, boost: float = 1e6) -> None:
        super().__init__()
        self.inner = inner
        self.invalid_mask = invalid_mask
        self.boost = boost

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if not torch.is_grad_enabled():
            out = out + self.invalid_mask.to(dtype=out.dtype, device=out.device) * self.boost
        return out


def test_fcn_board_size_invariance_and_architecture() -> None:
    net = MinesweeperFCN(in_channels=11, hidden_channels=128, num_layers=5)
    assert net.config == {"in_channels": 11, "hidden_channels": 128, "num_layers": 5}

    forbidden_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.MaxPool2d,
        nn.AvgPool2d,
        nn.AdaptiveAvgPool2d,
        nn.Linear,
    )
    conv_layers = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    assert len(conv_layers) == 6
    for module in net.modules():
        assert not isinstance(module, forbidden_types)
    for conv in conv_layers:
        assert torch.isfinite(conv.weight).all()
        assert torch.any(conv.weight != 0.0)
        assert conv.bias is not None
        assert torch.all(conv.bias == 0.0)

    rng = np.random.default_rng(123)
    for batch_size, rows, cols in ((1, 6, 6), (4, 9, 9), (2, 16, 16), (3, 16, 30)):
        x = torch.from_numpy(
            rng.uniform(0.0, 1.0, size=(batch_size, 11, rows, cols)).astype(np.float32)
        )
        out = net(x)
        assert out.shape == (batch_size, rows * cols)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()


def test_batch_encoder_matches_single_encode_board() -> None:
    boards = []

    env_empty = MinesweeperEnv(rows=6, cols=6, num_mines=5)
    env_empty.reset(seed=1)
    boards.append(env_empty.board.copy())

    for seed in range(2, 6):
        env = MinesweeperEnv(rows=6, cols=6, num_mines=5)
        env.reset(seed=seed)
        env.step(14)
        boards.append(env.board.copy())

    batch = np.stack(boards, axis=0)
    batch_encoded = encode_boards_batch(batch)
    assert batch_encoded.shape == (len(boards), 11, 6, 6)
    assert batch_encoded.dtype == np.float32

    for idx, board in enumerate(boards):
        np.testing.assert_array_equal(batch_encoded[idx], encode_board(board))

    rect_env = MinesweeperEnv(rows=16, cols=30, num_mines=99)
    rect_env.reset(seed=7)
    rect_env.step(8 * 30 + 15)
    rect_batch = encode_boards_batch(rect_env.board[None, ...])
    np.testing.assert_array_equal(rect_batch[0], encode_board(rect_env.board))


def test_d4_symmetry_square_and_rectangular_exactness() -> None:
    # Square board: verify all 8 dihedral transforms cell-by-cell
    for rows, cols in ((6, 6), (9, 9)):
        board = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
        mask = ((board % 3) == 0).reshape(-1)
        for k in (0, 1, 2, 3):
            for flip in (False, True):
                t_board = apply_d4_board(board, k=k, flip=flip)
                assert t_board.shape == (rows, cols)
                assert t_board.flags["C_CONTIGUOUS"]
                for r in range(rows):
                    for c in range(cols):
                        a = r * cols + c
                        a_prime = transform_d4_action(a, rows=rows, cols=cols, k=k, flip=flip)
                        r_prime, c_prime = divmod(a_prime, cols)
                        assert t_board[r_prime, c_prime] == board[r, c]
                        assert (t_board.reshape(-1)[a_prime] % 3 == 0) == mask[a]

    # Rectangular board: k in {0, 2} x {False, True} preserve shape; k in {1, 3} rejected
    for rows, cols in ((6, 9), (16, 30)):
        board = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
        for k in (1, 3):
            with pytest.raises(ValueError):
                apply_d4_board(board, k=k, flip=False)
            with pytest.raises(ValueError):
                transform_d4_action(0, rows=rows, cols=cols, k=k, flip=False)

        for k in (0, 2):
            for flip in (False, True):
                t_board = apply_d4_board(board, k=k, flip=flip)
                assert t_board.shape == (rows, cols)
                for r in range(rows):
                    for c in range(cols):
                        a = r * cols + c
                        a_prime = transform_d4_action(a, rows=rows, cols=cols, k=k, flip=flip)
                        r_prime, c_prime = divmod(a_prime, cols)
                        assert t_board[r_prime, c_prime] == board[r, c]

    # ReplayBuffer ring wraparound, anti-aliasing, and D4 sampling consistency
    buf = ReplayBuffer(capacity=8, rows=6, cols=6)
    env = MinesweeperEnv(rows=6, cols=6, num_mines=5)
    env.reset(seed=99)
    first_state = env.board.copy()
    next_obs, reward, terminated, truncated, info = env.step(0)
    assert not np.array_equal(first_state, info["board"])

    buf.push(first_state, 0, reward, info["board"], terminated or truncated)
    first_state.fill(8)  # mutating caller array must not alias buffer storage
    assert np.all(buf.states[0] == -1)

    for idx in range(12):
        s = np.full((6, 6), -1, dtype=np.int8)
        ns = np.full((6, 6), -1, dtype=np.int8)
        s[idx % 6, (idx * 2) % 6] = np.int8(idx % 9)
        ns[idx % 6, (idx * 2) % 6] = np.int8(idx % 9)
        ns[(idx + 1) % 6, (idx + 2) % 6] = np.int8(1)
        buf.push(s, idx % 36, 0.3, ns, False)
    assert len(buf) == 8

    rng = np.random.default_rng(77)
    with pytest.raises(ValueError, match="Cannot sample"):
        buf.sample(batch_size=32, rng=rng, augment=True)

    batch = buf.sample(batch_size=8, rng=rng, augment=True)
    assert batch["obs"].shape == (8, 11, 6, 6)
    assert batch["obs"].dtype == np.float32
    assert batch["next_obs"].shape == (8, 11, 6, 6)
    assert batch["next_masks"].shape == (8, 36)
    assert batch["next_masks"].dtype == np.bool_
    np.testing.assert_array_equal(batch["next_masks"], (batch["next_obs"][:, 0] == 1.0).reshape(8, 36))

    rect_buf = ReplayBuffer(capacity=16, rows=6, cols=9)
    for idx in range(10):
        s = np.full((6, 9), -1, dtype=np.int8)
        ns = np.full((6, 9), -1, dtype=np.int8)
        s[idx % 6, idx % 9] = np.int8(0)
        ns[idx % 6, idx % 9] = np.int8(0)
        rect_buf.push(s, (idx % 6) * 9 + (idx % 9), 0.3, ns, False)
    rect_batch = rect_buf.sample(batch_size=8, rng=rng, augment=True)
    assert rect_batch["obs"].shape == (8, 11, 6, 9)
    assert rect_batch["next_masks"].shape == (8, 54)
    np.testing.assert_array_equal(
        rect_batch["next_masks"], (rect_batch["next_obs"][:, 0] == 1.0).reshape(8, 54)
    )


def test_masked_action_selection_never_picks_revealed() -> None:
    agent = DDQNAgent(device="cpu")
    obs = np.zeros((11, 6, 6), dtype=np.float32)
    mask = np.zeros((36,), dtype=np.bool_)
    valid_indices = [5, 17, 29]
    mask[valid_indices] = True

    fixed_q = np.full((1, 36), 1e6, dtype=np.float32)
    fixed_q[0, valid_indices] = -10.0
    fixed_q[0, 17] = -5.0

    class _ConstantQNet(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.from_numpy(fixed_q).to(device=x.device)

    agent.online_net = _ConstantQNet()

    chosen = agent.select_action(obs, mask, epsilon=0.0)
    assert chosen == 17

    rng = np.random.default_rng(42)
    for _ in range(200):
        rand_action = agent.select_action(obs, mask, epsilon=1.0, rng=rng)
        assert rand_action in valid_indices

    with pytest.raises(ValueError, match="no valid actions"):
        agent.select_action(obs, np.zeros((36,), dtype=np.bool_), epsilon=0.0)


def test_masked_double_dqn_target_and_gradient_invariance() -> None:
    torch.manual_seed(0)
    agent_clean = DDQNAgent(hidden_channels=32, num_layers=3, device="cpu")
    agent_perturbed = DDQNAgent(hidden_channels=32, num_layers=3, device="cpu")
    agent_perturbed.online_net.load_state_dict(agent_clean.online_net.state_dict())
    agent_perturbed.target_net.load_state_dict(agent_clean.target_net.state_dict())

    rng = np.random.default_rng(10)
    batch_size = 6
    obs = rng.uniform(0.0, 1.0, size=(batch_size, 11, 6, 6)).astype(np.float32)
    next_obs = rng.uniform(0.0, 1.0, size=(batch_size, 11, 6, 6)).astype(np.float32)
    actions = np.array([1, 7, 14, 21, 28, 35], dtype=np.int32)
    rewards = np.array([0.3, -0.3, 1.0, -1.0, 0.3, 0.0], dtype=np.float32)
    dones = np.array([False, False, True, True, False, False], dtype=np.bool_)

    next_masks = np.zeros((batch_size, 36), dtype=np.bool_)
    next_masks[0, [2, 8, 15]] = True
    next_masks[1, [0, 35]] = True
    next_masks[2, [4, 5]] = True  # done=True with some unrevealed cells
    next_masks[3, [10]] = True     # done=True
    next_masks[4, :] = False       # all-masked guard case
    next_masks[5, [18, 19]] = True

    invalid_next_t = torch.from_numpy(~next_masks)
    agent_perturbed.online_net = _RevealedCellPerturber(
        agent_perturbed.online_net, invalid_mask=invalid_next_t, boost=1e6
    )
    agent_perturbed.target_net = _RevealedCellPerturber(
        agent_perturbed.target_net, invalid_mask=invalid_next_t, boost=1e6
    )

    rewards_t = torch.from_numpy(rewards)
    next_obs_t = torch.from_numpy(next_obs)
    next_masks_t = torch.from_numpy(next_masks)
    dones_t = torch.from_numpy(dones.astype(np.float32))

    targets_clean = agent_clean.compute_targets(rewards_t, next_obs_t, next_masks_t, dones_t)
    targets_perturbed = agent_perturbed.compute_targets(
        rewards_t, next_obs_t, next_masks_t, dones_t
    )
    assert torch.allclose(targets_clean, targets_perturbed, atol=0.0, rtol=0.0)
    # Terminal (indices 2, 3) and all-masked (index 4) must not bootstrap
    assert targets_clean[2].item() == pytest.approx(1.0)
    assert targets_clean[3].item() == pytest.approx(-1.0)
    assert targets_clean[4].item() == pytest.approx(0.3)

    batch = {
        "obs": obs,
        "actions": actions,
        "rewards": rewards,
        "next_obs": next_obs,
        "next_masks": next_masks,
        "dones": dones,
    }
    stats_clean = agent_clean.update(batch)
    stats_perturbed = agent_perturbed.update(batch)
    assert stats_clean == pytest.approx(stats_perturbed)

    for p_clean, p_pert in zip(
        agent_clean.online_net.parameters(),
        agent_perturbed.online_net.parameters(),
        strict=True,
    ):
        assert torch.allclose(p_clean, p_pert, atol=1e-7, rtol=0.0)


def test_target_network_soft_and_hard_sync() -> None:
    rng = np.random.default_rng(3)
    batch = {
        "obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "actions": np.array([0, 1, 2, 3], dtype=np.int32),
        "rewards": np.array([0.3, 0.3, -0.3, 1.0], dtype=np.float32),
        "next_obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "next_masks": np.ones((4, 36), dtype=np.bool_),
        "dones": np.array([False, False, False, True], dtype=np.bool_),
    }

    soft_agent = DDQNAgent(hidden_channels=16, num_layers=2, tau=0.05, device="cpu")
    init_target = [p.clone() for p in soft_agent.target_net.parameters()]
    soft_agent.update(batch)
    assert any(
        not torch.equal(p_now, p_init)
        for p_now, p_init in zip(soft_agent.target_net.parameters(), init_target, strict=True)
    )
    assert any(
        not torch.equal(p_t, p_o)
        for p_t, p_o in zip(
            soft_agent.target_net.parameters(), soft_agent.online_net.parameters(), strict=True
        )
    )

    hard_agent = DDQNAgent(
        hidden_channels=16, num_layers=2, hard_sync_every=2, device="cpu"
    )
    init_hard_target = [p.clone() for p in hard_agent.target_net.parameters()]
    hard_agent.update(batch)
    for p_now, p_init in zip(hard_agent.target_net.parameters(), init_hard_target, strict=True):
        assert torch.equal(p_now, p_init)

    hard_agent.update(batch)
    for p_t, p_o in zip(
        hard_agent.target_net.parameters(), hard_agent.online_net.parameters(), strict=True
    ):
        assert torch.equal(p_t, p_o)


def test_single_batch_overfit_reduces_loss_without_nan() -> None:
    torch.manual_seed(42)
    env = MinesweeperEnv(rows=6, cols=6, num_mines=5)
    buf = ReplayBuffer(capacity=128, rows=6, cols=6)
    rng = np.random.default_rng(42)

    episode_seed = 0
    while len(buf) < 32:
        env.reset(seed=episode_seed)
        episode_seed += 1
        done = False
        while not done and len(buf) < 32:
            state_board = env.board.copy()
            valid = np.flatnonzero(state_board.reshape(-1) == -1)
            action = int(rng.choice(valid))
            _, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            buf.push(state_board, action, float(reward), info["board"], done)

    fixed_batch = buf.sample(batch_size=16, rng=rng, augment=False)
    agent = DDQNAgent(in_channels=11, hidden_channels=128, num_layers=5, lr=1e-3, device="cpu")

    losses: list[float] = []
    for _ in range(100):
        stats = agent.update(fixed_batch)
        assert np.isfinite(stats["loss"])
        assert np.isfinite(stats["mean_q"])
        assert np.isfinite(stats["max_q"])
        losses.append(stats["loss"])

    assert losses[-1] < losses[0] * 0.2
    for param in agent.online_net.parameters():
        assert torch.isfinite(param).all()


def test_checkpoint_roundtrip_weights_only_and_full_resume(tmp_path: Path) -> None:
    torch.manual_seed(7)
    agent = DDQNAgent(hidden_channels=32, num_layers=3, lr=5e-4, device="cpu")
    rng = np.random.default_rng(7)
    batch = {
        "obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "actions": np.array([0, 5, 12, 20], dtype=np.int32),
        "rewards": np.array([0.3, -0.3, 1.0, -1.0], dtype=np.float32),
        "next_obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "next_masks": np.ones((4, 36), dtype=np.bool_),
        "dones": np.array([False, False, True, True], dtype=np.bool_),
    }
    for _ in range(3):
        agent.update(batch)

    ckpt_path = tmp_path / "test_ckpt.pt"
    meta = {"episode": 42, "epsilon": 0.5, "best_win_rate": 0.625}
    saved_path = agent.save_checkpoint(ckpt_path, metadata=meta)
    assert saved_path == ckpt_path
    assert ckpt_path.is_file()

    # Full resume
    resumed = DDQNAgent(hidden_channels=32, num_layers=3, lr=5e-4, device="cpu")
    loaded_meta = resumed.load_checkpoint(ckpt_path, weights_only=False)
    assert loaded_meta == meta
    assert resumed.update_steps == 3
    assert len(resumed.optimizer.state) > 0
    for p_a, p_b in zip(
        agent.online_net.parameters(), resumed.online_net.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)
    for p_a, p_b in zip(
        agent.target_net.parameters(), resumed.target_net.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)

    # Weights-only warm-start (--init-from)
    warm = DDQNAgent(hidden_channels=32, num_layers=3, lr=5e-4, device="cpu")
    warm_meta = warm.load_checkpoint(ckpt_path, weights_only=True)
    assert warm_meta == meta
    assert warm.update_steps == 0
    assert len(warm.optimizer.state) == 0
    for p_a, p_b in zip(
        agent.online_net.parameters(), warm.online_net.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)
    for p_a, p_b in zip(
        agent.online_net.parameters(), warm.target_net.parameters(), strict=True
    ):
        assert torch.equal(p_a, p_b)

    # Config mismatch check
    mismatched = DDQNAgent(hidden_channels=64, num_layers=3, device="cpu")
    with pytest.raises(ValueError, match="config"):
        mismatched.load_checkpoint(ckpt_path, weights_only=True)


def test_evaluate_pt_checkpoint_and_zero_shot_suite(tmp_path: Path) -> None:
    torch.manual_seed(21)
    agent = DDQNAgent(hidden_channels=16, num_layers=2, device="cpu")
    ckpt_path = tmp_path / "mini_6x6.pt"
    agent.save_checkpoint(ckpt_path, metadata={"episode": 10})

    agent_fn = load_checkpoint_agent(ckpt_path, device="cpu")
    for rows, cols, mines in ((6, 6, 5), (16, 30, 99)):
        res = evaluate_agent(
            agent_fn=agent_fn,
            rows=rows,
            cols=cols,
            num_mines=mines,
            num_games=2,
            seed=42,
        )
        assert 0.0 <= res["win_rate"] <= 100.0
        assert res["steps_per_sec"] > 0.0
        assert res["games"] == 2

    suite = run_zero_shot_suite(str(ckpt_path), num_games=2, seed=42, device="cpu")
    assert tuple(suite.keys()) == BOARD_ORDER
    for board_name in BOARD_ORDER:
        assert set(suite[board_name].keys()) == {"mini_6x6.pt", "heuristic", "random"}

    table = format_zero_shot_table(
        suite, agent_label="mini_6x6.pt", num_games=2, seed=42
    )
    for expected in (*BOARD_ORDER, "mini_6x6.pt", "heuristic", "random"):
        assert expected in table

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluate",
            "--agent",
            str(ckpt_path),
            "--zero-shot-suite",
            "--games",
            "2",
            "--device",
            "cpu",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Zero-Shot Transfer Suite" in proc.stdout
    assert "16x30" in proc.stdout


def test_replay_buffer_mine_oversampling_and_ring_wraparound() -> None:
    buf = ReplayBuffer(capacity=4, rows=6, cols=6)
    s = np.full((6, 6), -1, dtype=np.int8)
    ns = np.full((6, 6), -1, dtype=np.int8)

    # Push 2 mine hits and 2 safe transitions -> mine_count == 2
    buf.push(s, 0, -1.0, ns, True)
    buf.push(s, 1, 0.3, ns, False)
    buf.push(s, 2, -1.0, ns, True)
    buf.push(s, 3, 0.3, ns, False)
    assert buf.mine_count == 2

    rng = np.random.default_rng(123)
    batch = buf.sample(batch_size=4, rng=rng, augment=False, mine_sample_ratio=0.5)
    mine_mask = batch["dones"] & (batch["rewards"] <= -0.5)
    assert int(mine_mask.sum()) >= 2

    # Overwrite slot 0 (mine) and slot 1 (safe) with a safe and a mine transition
    buf.push(s, 4, 0.3, ns, False)
    assert buf.mine_count == 1
    buf.push(s, 5, -1.0, ns, True)
    assert buf.mine_count == 2

    # Overwrite remaining slots with safe transitions -> mine_count drops cleanly to 0
    for a in range(4):
        buf.push(s, a, 0.3, ns, False)
    assert buf.mine_count == 0
    fallback_batch = buf.sample(batch_size=4, rng=rng, augment=False, mine_sample_ratio=0.5)
    assert fallback_batch["obs"].shape == (4, 11, 6, 6)

    with pytest.raises(ValueError, match="mine_sample_ratio"):
        buf.sample(batch_size=4, mine_sample_ratio=1.5)


def test_ddqn_agent_ema_updates_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    agent = DDQNAgent(hidden_channels=16, num_layers=2, ema_decay=0.9, device="cpu")
    assert agent.ema_net is not None

    for p_e, p_o in zip(agent.ema_net.parameters(), agent.online_net.parameters(), strict=True):
        assert torch.equal(p_e, p_o)
        assert not p_e.requires_grad

    rng = np.random.default_rng(11)
    batch = {
        "obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "actions": np.array([0, 1, 2, 3], dtype=np.int32),
        "rewards": np.array([0.3, -0.3, 1.0, -1.0], dtype=np.float32),
        "next_obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "next_masks": np.ones((4, 36), dtype=np.bool_),
        "dones": np.array([False, False, True, True], dtype=np.bool_),
    }
    init_ema = [p.clone() for p in agent.ema_net.parameters()]
    agent.update(batch)

    assert any(
        not torch.equal(p_now, p_init)
        for p_now, p_init in zip(agent.ema_net.parameters(), init_ema, strict=True)
    )
    assert any(
        not torch.equal(p_e, p_o)
        for p_e, p_o in zip(agent.ema_net.parameters(), agent.online_net.parameters(), strict=True)
    )

    obs = rng.uniform(0.0, 1.0, size=(11, 6, 6)).astype(np.float32)
    mask = np.ones((36,), dtype=np.bool_)
    q_online = agent.predict_q_values(obs, mask, use_ema=False)
    q_ema = agent.predict_q_values(obs, mask, use_ema=True)
    assert not np.allclose(q_online, q_ema)
    assert agent.select_action(obs, mask, epsilon=0.0, use_ema=True) == int(np.argmax(q_ema))

    # Full resume preserves both online and EMA weights
    latest_ckpt = tmp_path / "latest.pt"
    agent.save_checkpoint(latest_ckpt, metadata={"episode": 5}, use_ema_as_model=False)
    resumed = DDQNAgent(hidden_channels=16, num_layers=2, ema_decay=0.9, device="cpu")
    resumed.load_checkpoint(latest_ckpt, weights_only=False)
    assert resumed.ema_net is not None
    for p_a, p_b in zip(agent.ema_net.parameters(), resumed.ema_net.parameters(), strict=True):
        assert torch.equal(p_a, p_b)

    # Best checkpoint saved with use_ema_as_model=True writes EMA weights into model_state_dict
    best_ckpt = tmp_path / "best.pt"
    agent.save_checkpoint(best_ckpt, metadata={"episode": 5}, use_ema_as_model=True)
    best_loaded = DDQNAgent(hidden_channels=16, num_layers=2, device="cpu")
    best_loaded.load_checkpoint(best_ckpt, weights_only=True)
    for p_e, p_loaded in zip(
        agent.ema_net.parameters(), best_loaded.online_net.parameters(), strict=True
    ):
        assert torch.equal(p_e, p_loaded)


def test_ddqn_agent_use_amp_cpu_fallback_safe(tmp_path: Path) -> None:
    agent = DDQNAgent(hidden_channels=16, num_layers=2, use_amp=True, device="cpu")
    assert agent.use_amp is False
    rng = np.random.default_rng(5)
    batch = {
        "obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "actions": np.array([0, 1, 2, 3], dtype=np.int32),
        "rewards": np.array([0.3, -0.3, 1.0, -1.0], dtype=np.float32),
        "next_obs": rng.uniform(0.0, 1.0, size=(4, 11, 6, 6)).astype(np.float32),
        "next_masks": np.ones((4, 36), dtype=np.bool_),
        "dones": np.array([False, False, True, True], dtype=np.bool_),
    }
    stats = agent.update(batch)
    assert np.isfinite(stats["loss"])
    ckpt_path = tmp_path / "amp_cpu.pt"
    agent.save_checkpoint(ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert raw["hyperparams"]["use_amp"] is False


def test_resnet_v2_12ch_invariance_and_d4_tta_equivariance(tmp_path: Path) -> None:
    from src.agent import MinesweeperResNetFCN, build_network

    net = build_network(in_channels=12, hidden_channels=32, num_layers=3, arch="resnet")
    assert isinstance(net, MinesweeperResNetFCN)
    assert net.config == {
        "arch": "resnet",
        "in_channels": 12,
        "hidden_channels": 32,
        "num_layers": 3,
    }
    for m in net.modules():
        assert not isinstance(m, (nn.BatchNorm2d, nn.MaxPool2d, nn.AvgPool2d, nn.Linear))

    rng = np.random.default_rng(19)
    for b, r, c in ((1, 6, 6), (2, 9, 9), (1, 16, 16), (2, 16, 30)):
        x = torch.from_numpy(rng.uniform(0.0, 1.0, size=(b, 12, r, c)).astype(np.float32))
        out = net(x)
        assert out.shape == (b, r * c)
        assert torch.isfinite(out).all()

    # Batch 12-ch encoding matches single encode_board bit-for-bit
    env = MinesweeperEnv(rows=6, cols=6, num_mines=5, include_mine_density=True)
    env.reset(seed=3)
    obs_single, _, _, _, info = env.step(14)
    obs_batch = encode_boards_batch(
        info["board"][None, ...], num_mines=5, include_mine_density=True
    )
    np.testing.assert_array_equal(obs_batch[0], obs_single)

    # TTA exact D4 equivariance on square (6x6) and rectangular (6x9) boards
    agent = DDQNAgent(in_channels=12, hidden_channels=16, num_layers=2, arch="resnet", device="cpu")
    agent.online_net.eval()
    for rows, cols, symmetries in (
        (6, 6, [(1, False), (2, True), (3, True)]),
        (6, 9, [(0, True), (2, False), (2, True)]),
    ):
        board = np.full((rows, cols), -1, dtype=np.int8)
        board[0, 1] = 2
        board[2, 3] = 1
        obs_orig = encode_board(board, num_mines=5, include_mine_density=True)
        q_orig = agent.predict_q_values(obs_orig, tta=True).reshape(rows, cols)

        for k, flip in symmetries:
            t_board = apply_d4_board(board, k=k, flip=flip)
            obs_t = encode_board(t_board, num_mines=5, include_mine_density=True)
            q_t = agent.predict_q_values(obs_t, tta=True).reshape(rows, cols)
            expected_q_t = apply_d4_board(q_orig, k=k, flip=flip)
            np.testing.assert_allclose(q_t, expected_q_t, atol=1e-5, rtol=1e-5)
