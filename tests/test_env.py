"""Comprehensive unit tests for MinesweeperEnv, baseline solvers, and configs."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest
import yaml

from src.env import (
    MinesweeperEnv,
    RandomValidSolver,
    SinglePointSolver,
    compute_frontier_mask,
    encode_board,
)
from src.evaluate import evaluate_agent

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_torch_not_imported_in_phase_1() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.env, src.evaluate; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_yaml_configs_load_valid_types() -> None:
    for filename, expected_rows, expected_cols, expected_mines in (
        ("board_6x6.yaml", 6, 6, 5),
        ("board_9x9.yaml", 9, 9, 10),
    ):
        cfg = yaml.safe_load((PROJECT_ROOT / "configs" / filename).read_text(encoding="utf-8"))
        assert cfg["board"]["rows"] == expected_rows
        assert cfg["board"]["cols"] == expected_cols
        assert cfg["board"]["num_mines"] == expected_mines
        assert cfg["model"]["hidden_channels"] == 128
        assert cfg["training"]["batch_size"] == 128
        assert cfg["training"]["buffer_size"] == 100000
        assert isinstance(cfg["training"]["gamma"], float)
        assert cfg["training"]["gamma"] == pytest.approx(0.15)
        assert isinstance(cfg["training"]["lr"], float)
        assert cfg["training"]["lr"] == pytest.approx(1e-3)
        assert isinstance(cfg["training"]["lr_min"], float)
        assert cfg["training"]["lr_min"] == pytest.approx(1e-4)
        assert cfg["logging"]["csv"] is True
        assert cfg["logging"]["tensorboard"] is True

    cfg_9 = yaml.safe_load((PROJECT_ROOT / "configs" / "board_9x9.yaml").read_text(encoding="utf-8"))
    assert cfg_9["training"]["eps_decay_episodes"] == 35000
    assert cfg_9["training"]["lr_gate_on_eps_floor"] is True
    assert cfg_9["evaluation"]["eval_games"] == 500

    cfg_ft = yaml.safe_load((PROJECT_ROOT / "configs" / "finetune_9x9.yaml").read_text(encoding="utf-8"))
    assert cfg_ft["board"] == {"rows": 9, "cols": 9, "num_mines": 10}
    assert cfg_ft["model"]["in_channels"] == 11
    assert cfg_ft["training"]["finetune"] is True
    assert cfg_ft["training"]["min_buffer_size"] == 15000
    assert cfg_ft["training"]["lr"] == pytest.approx(1e-4)
    assert cfg_ft["training"]["lr_min"] == pytest.approx(3e-5)
    assert cfg_ft["training"]["lr_schedule"] == "cosine"
    assert cfg_ft["evaluation"]["eval_games"] == 500

    cfg_pol = yaml.safe_load((PROJECT_ROOT / "configs" / "polish_9x9.yaml").read_text(encoding="utf-8"))
    assert cfg_pol["board"] == {"rows": 9, "cols": 9, "num_mines": 10}
    assert cfg_pol["model"]["in_channels"] == 11
    assert cfg_pol["training"]["buffer_size"] == 500000
    assert cfg_pol["training"]["min_buffer_size"] == 20000
    assert cfg_pol["training"]["lr"] == pytest.approx(3e-5)
    assert cfg_pol["training"]["lr_min"] == pytest.approx(5e-6)
    assert cfg_pol["training"]["ema_decay"] == pytest.approx(0.999)
    assert cfg_pol["training"]["mine_sample_ratio"] == pytest.approx(0.15)
    assert cfg_pol["training"]["eps_start"] == pytest.approx(0.04)
    assert cfg_pol["training"]["eps_end"] == pytest.approx(0.03)
    assert cfg_pol["evaluation"]["eval_games"] == 500

    for fname, r, c, m, min_buf, lr in (
        ("board_16x16.yaml", 16, 16, 40, 20000, 1e-4),
        ("board_16x30.yaml", 16, 30, 99, 30000, 5e-5),
    ):
        cfg_big = yaml.safe_load((PROJECT_ROOT / "configs" / fname).read_text(encoding="utf-8"))
        assert cfg_big["board"] == {"rows": r, "cols": c, "num_mines": m}
        assert cfg_big["model"]["in_channels"] == 11
        assert cfg_big["training"]["buffer_size"] == 500000
        assert cfg_big["training"]["min_buffer_size"] == min_buf
        assert cfg_big["training"]["train_every"] == 4
        assert cfg_big["training"]["use_amp"] is True
        assert cfg_big["training"]["lr"] == pytest.approx(lr)
        assert cfg_big["training"]["ema_decay"] == pytest.approx(0.999)
        assert cfg_big["training"]["mine_sample_ratio"] == pytest.approx(0.15)

    for fname, r, c, m, gamma in (
        ("v2_resnet_9x9.yaml", 9, 9, 10, 0.30),
        ("v2_resnet_16x16.yaml", 16, 16, 40, 0.35),
        ("v2_resnet_16x30.yaml", 16, 30, 99, 0.35),
    ):
        cfg_v2 = yaml.safe_load((PROJECT_ROOT / "configs" / fname).read_text(encoding="utf-8"))
        assert cfg_v2["board"] == {"rows": r, "cols": c, "num_mines": m}
        assert cfg_v2["model"] == {
            "arch": "resnet",
            "in_channels": 12,
            "hidden_channels": 128,
            "num_layers": 8,
        }
        assert cfg_v2["training"]["gamma"] == pytest.approx(gamma)
        assert cfg_v2["training"]["use_amp"] is True
        assert cfg_v2["training"]["buffer_size"] == 500000

    env_12 = MinesweeperEnv(rows=6, cols=6, num_mines=5, include_mine_density=True)
    obs12, info12 = env_12.reset(seed=7)
    assert obs12.shape == (12, 6, 6)
    assert np.allclose(obs12[11], 5.0 / 36.0)
    obs12_next, _, _, _, info12_next = env_12.step(14)
    unrev = max(1, int(np.count_nonzero(info12_next["board"] == -1)))
    assert np.allclose(obs12_next[11], np.clip(5.0 / unrev, 0.0, 1.0))


def test_env_constructor_validation() -> None:
    with pytest.raises(ValueError):
        MinesweeperEnv(rows=1, cols=5, num_mines=1)
    with pytest.raises(ValueError):
        MinesweeperEnv(rows=5, cols=1, num_mines=1)
    with pytest.raises(ValueError):
        MinesweeperEnv(rows=4, cols=4, num_mines=0)
    with pytest.raises(ValueError):
        MinesweeperEnv(rows=4, cols=4, num_mines=16)
    with pytest.raises(ValueError):
        MinesweeperEnv(rows=4, cols=4, num_mines=3, render_mode="human")


def test_corner_edge_and_interior_neighbor_counts() -> None:
    env = MinesweeperEnv(rows=4, cols=4, num_mines=4)
    env.reset(seed=0)
    mines = np.zeros((4, 4), dtype=np.bool_)
    # Surround corner (0, 0), touch edge (0, 2), and surround interior (2, 2).
    mines[0, 1] = True
    mines[1, 0] = True
    mines[1, 1] = True
    mines[3, 3] = True
    env.set_mines(mines)

    assert env._neighbor_counts[0, 0] == 3  # corner adjacent to (0,1), (1,0), (1,1)
    assert env._neighbor_counts[0, 2] == 2  # edge adjacent to (0,1), (1,1)
    assert env._neighbor_counts[2, 2] == 2  # interior adjacent to (1,1), (3,3)
    assert env._neighbor_counts[3, 0] == 0  # opposite corner has no adjacent mines


def test_first_click_3x3_safe_zone_across_100_seeds() -> None:
    env = MinesweeperEnv(rows=6, cols=6, num_mines=5)
    first_clicks = [(0, 0), (0, 3), (2, 2), (5, 5)]
    for seed in range(100):
        r0, c0 = first_clicks[seed % len(first_clicks)]
        _, info = env.reset(seed=seed)
        assert not env.mines_placed
        _, reward, terminated, truncated, info = env.step(r0 * 6 + c0)
        assert not truncated
        assert env.mines_placed
        assert int(np.count_nonzero(env.mines)) == 5
        assert info["status"] != "lost"
        assert reward in (0.0, 1.0)
        if not terminated:
            assert reward == 0.0

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < 6 and 0 <= nc < 6:
                    assert not env.mines[nr, nc]


def test_first_click_dense_board_fallback_to_single_tile_safe() -> None:
    # 3x3 board has 9 cells; 5 mines leaves 4 cells < 9, so 3x3 safe zone cannot fit.
    env = MinesweeperEnv(rows=3, cols=3, num_mines=5)
    for seed in range(25):
        env.reset(seed=seed)
        _, reward, _, _, info = env.step(4)  # center (1, 1)
        assert not env.mines[1, 1]
        assert int(np.count_nonzero(env.mines)) == 5
        assert info["status"] != "lost"
        assert reward in (0.0, 1.0)


def test_bfs_zero_cascade_completeness_and_boundary_numbers() -> None:
    env = MinesweeperEnv(rows=5, cols=5, num_mines=2)
    env.reset(seed=1)
    mines = np.zeros((5, 5), dtype=np.bool_)
    mines[0, 3] = True
    mines[4, 4] = True
    env.set_mines(mines)

    # Click (2, 0), which has neighbor count 0 and should cascade across the zero region
    # up to the numbered boundary around (0, 3) and (4, 4), leaving (0, 4) unrevealed behind mine (0, 3).
    _, reward, terminated, _, info = env.step(2 * 5 + 0)
    assert reward == 0.0
    assert not terminated
    assert env.board[0, 2] == 1
    assert env.board[1, 2] == 1
    assert env.board[1, 3] == 1
    assert env.board[3, 3] == 1
    assert env.board[3, 4] == 1
    assert env.board[4, 3] == 1
    assert env.board[0, 3] == -1
    assert env.board[4, 4] == -1
    # (0, 4) is isolated behind mine (0, 3) and (1, 4)=1 stops the flood fill.
    assert env.board[0, 4] == -1
    assert info["safe_cleared"] == 22


def test_iterative_bfs_large_board_no_recursion_error() -> None:
    env = MinesweeperEnv(rows=30, cols=30, num_mines=1)
    env.reset(seed=7)
    mines = np.zeros((30, 30), dtype=np.bool_)
    mines[29, 29] = True
    env.set_mines(mines)

    _, reward, terminated, _, info = env.step(0)
    assert terminated
    assert reward == 1.0
    assert info["status"] == "won"
    assert info["safe_cleared"] == 899


def test_all_reward_cases_and_invalid_click_guard() -> None:
    # 1. Immediate win on Move 1 -> +1.0
    env_imm = MinesweeperEnv(rows=3, cols=3, num_mines=1)
    env_imm.reset(seed=0)
    mines_imm = np.zeros((3, 3), dtype=np.bool_)
    mines_imm[2, 2] = True
    env_imm.set_mines(mines_imm)
    _, reward, terminated, _, info = env_imm.step(0)
    assert reward == pytest.approx(1.0)
    assert terminated
    assert info["status"] == "won"

    # 2. Controlled board testing Move 1 (0.0), invalid click (0.0), blind guess (-0.3),
    #    frontier click (+0.3, flat even across a flood fill), win (+1.0), and mine hit (-1.0).
    env = MinesweeperEnv(rows=4, cols=4, num_mines=2)
    env.reset(seed=0)
    mines = np.zeros((4, 4), dtype=np.bool_)
    mines[0, 1] = True
    mines[1, 1] = True
    env.set_mines(mines)

    # Move 1 at (0, 0): clue=2 (no cascade) -> reward 0.0
    obs1, reward, terminated, _, info = env.step(0)
    assert reward == pytest.approx(0.0)
    assert not terminated
    assert info["was_frontier"] is False
    assert info["invalid_action"] is False
    assert obs1.shape == (11, 4, 4)

    # Invalid / already-revealed click on (0, 0) -> reward 0.0, no mutation
    board_before = info["board"].copy()
    step_before = env.step_count
    obs_inv, reward, terminated, _, info_inv = env.step(0)
    assert reward == pytest.approx(0.0)
    assert not terminated
    assert info_inv["invalid_action"] is True
    assert env.step_count == step_before
    assert np.array_equal(info_inv["board"], board_before)
    assert np.array_equal(obs_inv, obs1)

    # Subsequent blind guess at (3, 0): 0 revealed neighbors, clue=0 -> floods right side, flat -0.3
    _, reward, terminated, _, info_blind = env.step(3 * 4 + 0)
    assert reward == pytest.approx(-0.3)
    assert not terminated
    assert info_blind["was_frontier"] is False

    # Verify flat +0.3 when a frontier click triggers a multi-cell BFS cascade without winning,
    # and verify mine hit -> -1.0.
    # Place mines at (1, 0), (1, 1), and (3, 2), (2, 3) on 4x4 so (3, 3) stays isolated behind mines.
    env2 = MinesweeperEnv(rows=4, cols=4, num_mines=4)
    env2.reset(seed=0)
    mines2 = np.zeros((4, 4), dtype=np.bool_)
    mines2[1, 0] = True
    mines2[1, 1] = True
    mines2[2, 3] = True
    mines2[3, 2] = True
    env2.set_mines(mines2)

    # Move 1 at (0, 0): clue=2
    env2.step(0)
    # Move 2 at (0, 1): frontier of (0, 0) with clue=2 -> +0.3
    _, reward, terminated, _, info_f = env2.step(1)
    assert reward == pytest.approx(0.3)
    assert not terminated
    assert info_f["was_frontier"] is True

    # Move 3 at (0, 2): frontier of (0, 1) with clue=1 -> +0.3
    env2.step(2)
    # Move 4 at (0, 3): frontier of (0, 2) with clue=0 -> BFS cascade, still leaves (3, 3) unrevealed -> flat +0.3
    _, reward, terminated, _, info_cascade = env2.step(3)
    assert reward == pytest.approx(0.3)
    assert not terminated
    assert info_cascade["was_frontier"] is True
    assert info_cascade["safe_cleared"] > 4

    # Mine hit -> -1.0 and terminated
    _, reward, terminated, _, info_mine = env2.step(1 * 4 + 0)
    assert reward == pytest.approx(-1.0)
    assert terminated
    assert info_mine["status"] == "lost"


def test_observation_tensor_immutability_channels_and_mask() -> None:
    env = MinesweeperEnv(rows=5, cols=5, num_mines=3)
    obs, info = env.reset(seed=123)
    assert obs.shape == (11, 5, 5)
    assert obs.dtype == np.float32
    assert np.all(obs[0] == 1.0)
    assert np.all(obs[1:] == 0.0)
    assert np.array_equal(info["action_mask"], (info["board"] == -1).reshape(-1))

    # Mutate returned arrays and verify env internal state is unaffected
    obs.fill(99.0)
    info["board"].fill(7)
    info["action_mask"].fill(0)
    assert np.all(env.board == -1)

    terminated = False
    rng = np.random.default_rng(123)
    while not terminated:
        valid = np.flatnonzero((env.board == -1).reshape(-1))
        action = int(rng.choice(valid))
        step_obs, _, terminated, _, step_info = env.step(action)
        assert step_obs.shape == (11, 5, 5)
        assert step_obs.dtype == np.float32
        # Channels 0..9 form an exact one-hot partition at every cell
        assert np.allclose(step_obs[:10].sum(axis=0), 1.0)
        # Channel 10 matches compute_frontier_mask
        expected_frontier = compute_frontier_mask(step_info["board"]).astype(np.float32)
        assert np.array_equal(step_obs[10], expected_frontier)
        # action_mask matches (board == -1).reshape(-1) at every step
        assert np.array_equal(
            step_info["action_mask"],
            (step_info["board"] == -1).reshape(-1).astype(np.int8),
        )
        # Re-encoding board gives identical tensor as a fresh array
        re_encoded = encode_board(step_info["board"])
        assert np.array_equal(step_obs, re_encoded)
        assert re_encoded is not step_obs


def test_seed_determinism() -> None:
    env_a = MinesweeperEnv(6, 6, 5)
    env_b = MinesweeperEnv(6, 6, 5)
    obs_a, info_a = env_a.reset(seed=99)
    obs_b, info_b = env_b.reset(seed=99)
    assert np.array_equal(obs_a, obs_b)

    for action in (0, 14, 21, 35):
        ra = env_a.step(action)
        rb = env_b.step(action)
        assert np.array_equal(ra[0], rb[0])
        assert ra[1] == rb[1]
        assert ra[2] == rb[2]
        assert np.array_equal(ra[4]["board"], rb[4]["board"])


def test_gymnasium_check_env() -> None:
    check_env(MinesweeperEnv(6, 6, 5), skip_render_check=True)
    check_env(MinesweeperEnv(9, 9, 10), skip_render_check=True)


def test_single_point_solver_deduction_and_scoring() -> None:
    # Construct a 5x6 board where:
    # - (0, 0) = 1 with only (0, 1) hidden -> (0, 1) is inferred mine (-1.0)
    # - (0, 2) = 1 with hidden neighbors (0, 1) and (1, 2) -> (1, 2) is guaranteed safe (+1.0)
    # - (3, 1) = 1 with hidden neighbors (3, 2) and (4, 2) -> ambiguous frontier (0.2)
    # - (4, 5) has no revealed neighbors -> blind fallback (0.0)
    board = np.array(
        [
            [1, -1, 1, 0, 0, 0],
            [1, 1, -1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 1, -1, -1, -1, -1],
            [0, 0, -1, -1, -1, -1],
        ],
        dtype=np.int8,
    )
    action_mask = (board == -1).reshape(-1).astype(np.int8)
    solver = SinglePointSolver(seed=0)
    scores = solver.score_actions(board, action_mask)

    assert scores[0, 0] is None
    assert scores[0, 1] == pytest.approx(-1.0)
    assert scores[1, 2] == pytest.approx(1.0)
    assert scores[3, 2] == pytest.approx(0.2)
    assert scores[4, 5] == pytest.approx(0.0)

    # SinglePointSolver must choose the guaranteed safe tile (1, 2) = index 8
    chosen = solver.select_action(board, action_mask)
    assert chosen == 1 * 6 + 2


def test_single_point_outperforms_random_on_6x6() -> None:
    random_metrics = evaluate_agent(
        RandomValidSolver(seed=42),
        rows=6,
        cols=6,
        num_mines=5,
        num_games=200,
        seed=42,
    )
    heuristic_metrics = evaluate_agent(
        SinglePointSolver(seed=42),
        rows=6,
        cols=6,
        num_mines=5,
        num_games=200,
        seed=42,
    )
    assert heuristic_metrics["win_rate"] > random_metrics["win_rate"] + 30.0
    assert heuristic_metrics["frontier_click_ratio"] > random_metrics["frontier_click_ratio"]
