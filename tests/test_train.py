"""Integration tests for the headless DDQN training loop (src/train.py)."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch
import yaml

from src.train import CSV_COLUMNS, load_config, main, train


def _write_test_config(
    tmp_path: Path,
    *,
    name: str,
    rows: int,
    cols: int,
    num_mines: int,
    episodes: int = 10,
    eval_every: int = 5,
    eval_games: int = 4,
    checkpoint_every: int = 5,
    tensorboard: bool = True,
) -> Path:
    cfg: dict[str, Any] = {
        "board": {"rows": rows, "cols": cols, "num_mines": num_mines},
        "model": {"in_channels": 11, "hidden_channels": 16, "num_layers": 2},
        "training": {
            "episodes": episodes,
            "seed": 42,
            "batch_size": 8,
            "buffer_size": 128,
            "min_buffer_size": 16,
            "train_every": 1,
            "gamma": 0.15,
            "lr": 1.0e-3,
            "lr_min": 1.0e-4,
            "lr_patience": 2,
            "lr_factor": 0.5,
            "tau": 0.05,
            "hard_sync_every": None,
            "eps_start": 1.0,
            "eps_end": 0.05,
            "eps_decay_episodes": 8,
            "grad_clip": 1.0,
        },
        "evaluation": {"eval_every": eval_every, "eval_games": eval_games, "eval_seed": 42},
        "checkpointing": {
            "dir": str(tmp_path / "checkpoints"),
            "checkpoint_every": checkpoint_every,
        },
        "logging": {
            "csv": True,
            "csv_dir": str(tmp_path / "logs"),
            "tensorboard": tensorboard,
            "tensorboard_dir": str(tmp_path / "runs"),
        },
    }
    cfg_path = tmp_path / name
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def test_train_smoke_checkpoints_csv_and_tensorboard(tmp_path: Path) -> None:
    cfg_path = _write_test_config(
        tmp_path, name="board_6x6.yaml", rows=6, cols=6, num_mines=5, episodes=10
    )

    summary = main(
        [
            "--config",
            str(cfg_path),
            "--episodes",
            "10",
            "--device",
            "cpu",
            "--run-name",
            "unit_6x6",
        ]
    )

    ckpt_dir = tmp_path / "checkpoints"
    assert (ckpt_dir / "best_6x6.pt").is_file()
    assert (ckpt_dir / "unit_6x6_latest.pt").is_file()
    assert (ckpt_dir / "unit_6x6_ep_000005.pt").is_file()
    assert (ckpt_dir / "unit_6x6_ep_000010.pt").is_file()
    assert summary["last_episode"] == 10
    assert summary["total_steps"] > 0

    csv_path = tmp_path / "logs" / "unit_6x6.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 3  # header + episode 5 + episode 10
    assert [int(r[0]) for r in rows[1:]] == [5, 10]
    for data_row in rows[1:]:
        for cell in data_row:
            assert math.isfinite(float(cell))

    tb_events = list((tmp_path / "runs" / "unit_6x6").glob("events.out.tfevents.*"))
    assert len(tb_events) >= 1


def test_train_init_from_cross_board_6x6_to_9x9(tmp_path: Path) -> None:
    cfg_6 = _write_test_config(
        tmp_path,
        name="board_6x6.yaml",
        rows=6,
        cols=6,
        num_mines=5,
        episodes=5,
        eval_every=5,
        checkpoint_every=5,
        tensorboard=False,
    )
    main(
        [
            "--config",
            str(cfg_6),
            "--device",
            "cpu",
            "--run-name",
            "pre_6x6",
        ]
    )
    init_ckpt = tmp_path / "checkpoints" / "best_6x6.pt"
    assert init_ckpt.is_file()

    cfg_9 = _write_test_config(
        tmp_path,
        name="board_9x9.yaml",
        rows=9,
        cols=9,
        num_mines=10,
        episodes=5,
        eval_every=5,
        checkpoint_every=5,
        tensorboard=False,
    )
    summary = main(
        [
            "--config",
            str(cfg_9),
            "--init-from",
            str(init_ckpt),
            "--device",
            "cpu",
            "--run-name",
            "warm_9x9",
        ]
    )

    ckpt_dir = tmp_path / "checkpoints"
    assert (ckpt_dir / "best_9x9.pt").is_file()
    assert (ckpt_dir / "warm_9x9_latest.pt").is_file()
    assert summary["last_episode"] == 5

    loaded = torch.load(ckpt_dir / "warm_9x9_latest.pt", map_location="cpu", weights_only=False)
    meta = loaded["metadata"]
    assert meta["episode"] == 5
    assert meta["board"] == {"rows": 9, "cols": 9, "num_mines": 10}


def test_train_resume_continues_episode_numbering(tmp_path: Path) -> None:
    cfg_path = _write_test_config(
        tmp_path,
        name="board_6x6.yaml",
        rows=6,
        cols=6,
        num_mines=5,
        episodes=5,
        eval_every=5,
        checkpoint_every=5,
        tensorboard=False,
    )
    first = main(
        [
            "--config",
            str(cfg_path),
            "--episodes",
            "5",
            "--device",
            "cpu",
            "--run-name",
            "resume_6x6",
        ]
    )
    latest_ckpt = tmp_path / "checkpoints" / "resume_6x6_latest.pt"
    first_loaded = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    assert first_loaded["metadata"]["episode"] == 5
    first_update_steps = int(first_loaded["update_steps"])

    second = main(
        [
            "--config",
            str(cfg_path),
            "--resume",
            str(latest_ckpt),
            "--episodes",
            "10",
            "--device",
            "cpu",
            "--run-name",
            "resume_6x6",
        ]
    )
    second_loaded = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
    assert second_loaded["metadata"]["episode"] == 10
    assert second["total_steps"] > first["total_steps"]
    assert int(second_loaded["update_steps"]) > first_update_steps

    csv_path = tmp_path / "logs" / "resume_6x6.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 3  # single header + episode 5 + episode 10
    assert [int(r[0]) for r in rows[1:]] == [5, 10]


def test_train_mutually_exclusive_flags_and_strict_decoupling(tmp_path: Path) -> None:
    cfg_path = _write_test_config(
        tmp_path, name="board_6x6.yaml", rows=6, cols=6, num_mines=5, episodes=2
    )
    dummy_ckpt = tmp_path / "dummy.pt"
    dummy_ckpt.write_bytes(b"")

    with pytest.raises(SystemExit):
        main(
            [
                "--config",
                str(cfg_path),
                "--init-from",
                str(dummy_ckpt),
                "--resume",
                str(dummy_ckpt),
            ]
        )

    cfg = load_config(cfg_path)
    with pytest.raises(ValueError, match="mutually exclusive|both"):
        train(cfg, init_from=dummy_ckpt, resume=dummy_ckpt)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.train; "
                "assert 'fastapi' not in sys.modules; "
                "assert 'uvicorn' not in sys.modules; "
                "assert 'src.web' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_train_tensorboard_graceful_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_test_config(
        tmp_path,
        name="board_6x6.yaml",
        rows=6,
        cols=6,
        num_mines=5,
        episodes=4,
        eval_every=4,
        checkpoint_every=4,
        tensorboard=True,
    )
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)

    with pytest.warns(RuntimeWarning, match="TensorBoard logging disabled"):
        summary = main(
            [
                "--config",
                str(cfg_path),
                "--device",
                "cpu",
                "--run-name",
                "tb_fallback",
            ]
        )

    assert summary["tb_dir"] is None
    assert (tmp_path / "checkpoints" / "tb_fallback_latest.pt").is_file()
    assert (tmp_path / "logs" / "tb_fallback.csv").is_file()


def test_plateau_lr_gated_until_epsilon_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _write_test_config(
        tmp_path,
        name="gated_plateau.yaml",
        rows=6,
        cols=6,
        num_mines=5,
        episodes=6,
        eval_every=1,
        eval_games=2,
        checkpoint_every=10,
        tensorboard=False,
    )
    cfg = load_config(cfg_path)
    cfg["training"]["min_buffer_size"] = 4
    cfg["training"]["batch_size"] = 4
    cfg["training"]["lr"] = 1.0e-3
    cfg["training"]["lr_min"] = 1.0e-4
    cfg["training"]["lr_patience"] = 1
    cfg["training"]["lr_factor"] = 0.5
    cfg["training"]["lr_schedule"] = "plateau"
    cfg["training"]["lr_gate_on_eps_floor"] = True
    cfg["training"]["eps_start"] = 1.0
    cfg["training"]["eps_end"] = 0.01
    cfg["training"]["eps_decay_episodes"] = 2

    def constant_eval(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "win_rate": 50.0,
            "mean_safe_cleared_pct": 75.0,
            "frontier_click_ratio": 90.0,
            "steps_per_sec": 100.0,
        }

    monkeypatch.setattr("src.train.evaluate_agent", constant_eval)
    summary = train(cfg, run_name="gated_run", device="cpu")

    with summary["csv_path"].open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 6
    lrs = [float(r["lr"]) for r in rows]
    # Episodes 1 and 2 have epsilon > eps_end, so LR must remain gated at 1e-3.
    assert lrs[0] == pytest.approx(1e-3)
    assert lrs[1] == pytest.approx(1e-3)
    # After epsilon reaches 0.01 on ep 3 and plateaus past patience=1, LR steps down.
    assert lrs[-1] < 1e-3


def test_cosine_lr_schedule_decays_monotonically(tmp_path: Path) -> None:
    cfg_path = _write_test_config(
        tmp_path,
        name="cosine.yaml",
        rows=6,
        cols=6,
        num_mines=5,
        episodes=8,
        eval_every=1,
        eval_games=2,
        checkpoint_every=10,
        tensorboard=False,
    )
    cfg = load_config(cfg_path)
    cfg["training"]["min_buffer_size"] = 4
    cfg["training"]["batch_size"] = 4
    cfg["training"]["lr"] = 1.0e-4
    cfg["training"]["lr_min"] = 3.0e-5
    cfg["training"]["lr_schedule"] = "cosine"
    cfg["training"]["eps_start"] = 0.015
    cfg["training"]["eps_end"] = 0.01
    cfg["training"]["eps_decay_episodes"] = 6

    summary = train(cfg, run_name="cosine_run", device="cpu")
    with summary["csv_path"].open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    lrs = [float(r["lr"]) for r in rows]
    assert len(lrs) == 8
    for i in range(len(lrs) - 1):
        assert lrs[i] >= lrs[i + 1] - 1e-12
    assert lrs[-1] < lrs[0]
    assert lrs[-1] == pytest.approx(3.0e-5, rel=1e-3)


def test_finetune_resume_overrides_and_buffer_warmup(tmp_path: Path) -> None:
    cfg_9 = _write_test_config(
        tmp_path,
        name="base_9x9.yaml",
        rows=9,
        cols=9,
        num_mines=10,
        episodes=5,
        eval_every=5,
        eval_games=4,
        checkpoint_every=5,
        tensorboard=False,
    )
    base_summary = main(
        [
            "--config",
            str(cfg_9),
            "--device",
            "cpu",
            "--run-name",
            "base_9x9",
        ]
    )
    base_ckpt = tmp_path / "checkpoints" / "base_9x9_latest.pt"
    base_loaded = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    base_updates = int(base_loaded["update_steps"])

    # Warm-up gate check: with high min_buffer_size, zero gradient updates should occur
    gated = main(
        [
            "--config",
            str(cfg_9),
            "--resume",
            str(base_ckpt),
            "--finetune",
            "--episodes",
            "2",
            "--min-buffer-size",
            "10000",
            "--lr",
            "1e-4",
            "--lr-min",
            "3e-5",
            "--lr-schedule",
            "cosine",
            "--eps-start",
            "0.015",
            "--eps-end",
            "0.01",
            "--eval-every",
            "2",
            "--eval-games",
            "2",
            "--device",
            "cpu",
            "--run-name",
            "ft_warmup_gate",
        ]
    )
    assert gated["last_episode"] == 7
    assert gated["warmup_completed"] is False
    assert gated["update_steps"] == base_updates

    # Reachable warm-up + overrides check
    ft = main(
        [
            "--config",
            str(cfg_9),
            "--resume",
            str(base_ckpt),
            "--finetune",
            "--episodes",
            "10",
            "--min-buffer-size",
            "8",
            "--lr",
            "1e-4",
            "--lr-min",
            "3e-5",
            "--lr-schedule",
            "cosine",
            "--eps-start",
            "0.015",
            "--eps-end",
            "0.01",
            "--eps-decay-episodes",
            "8",
            "--eval-every",
            "5",
            "--eval-games",
            "2",
            "--device",
            "cpu",
            "--run-name",
            "ft_9x9",
        ]
    )
    assert ft["last_episode"] == 15
    assert ft["warmup_completed"] is True
    assert ft["update_steps"] > base_updates
    assert ft["best_win_rate"] >= base_summary["best_win_rate"]

    with ft["csv_path"].open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["episode"]) for r in rows] == [10, 15]
    assert float(rows[0]["epsilon"]) <= 0.015
    assert float(rows[-1]["epsilon"]) == pytest.approx(0.01)
    assert float(rows[0]["lr"]) <= 1.0e-4 + 1e-12
    assert 3.0e-5 - 1e-12 <= float(rows[-1]["lr"]) < float(rows[0]["lr"])


def test_evaluate_cli_pt_checkpoint_and_zero_shot_boards(tmp_path: Path) -> None:
    from src.agent import DDQNAgent
    from src.evaluate import main as eval_main

    agent = DDQNAgent(in_channels=11, hidden_channels=16, num_layers=2, device="cpu")
    ckpt = tmp_path / "tiny_9x9.pt"
    agent.save_checkpoint(ckpt, metadata={"episode": 12})

    results = eval_main(
        [
            "--agent",
            str(ckpt),
            "--boards",
            "6x6",
            "9x9",
            "--games",
            "4",
            "--seed",
            "42",
            "--device",
            "cpu",
        ]
    )
    assert [r["board"] for r in results] == ["6x6", "9x9"]
    for res in results:
        assert res["games"] == 4
        assert math.isfinite(res["win_rate"])
        assert math.isfinite(res["mean_safe_cleared_pct"])
        assert math.isfinite(res["frontier_click_ratio"])


def test_train_polish_ema_mine_oversampling_and_run_best_checkpoint(tmp_path: Path) -> None:
    cfg_9 = _write_test_config(
        tmp_path,
        name="polish_9x9.yaml",
        rows=9,
        cols=9,
        num_mines=10,
        episodes=8,
        eval_every=4,
        eval_games=2,
        checkpoint_every=8,
        tensorboard=False,
    )
    summary = main(
        [
            "--config",
            str(cfg_9),
            "--buffer-size",
            "256",
            "--min-buffer-size",
            "8",
            "--ema-decay",
            "0.99",
            "--mine-sample-ratio",
            "0.25",
            "--lr",
            "3e-5",
            "--lr-min",
            "5e-6",
            "--lr-schedule",
            "cosine",
            "--eps-start",
            "0.04",
            "--eps-end",
            "0.03",
            "--device",
            "cpu",
            "--run-name",
            "polish_unit",
        ]
    )

    ckpt_dir = tmp_path / "checkpoints"
    best_board = ckpt_dir / "best_9x9.pt"
    run_best = ckpt_dir / "polish_unit_best.pt"
    latest = ckpt_dir / "polish_unit_latest.pt"
    assert best_board.is_file()
    assert run_best.is_file()
    assert latest.is_file()
    assert summary["run_best_checkpoint"] == run_best

    best_raw = torch.load(run_best, map_location="cpu", weights_only=False)
    assert best_raw["metadata"]["weights_source"] == "ema"
    assert best_raw["metadata"]["ema_decay"] == pytest.approx(0.99)
    assert best_raw["metadata"]["mine_sample_ratio"] == pytest.approx(0.25)

    latest_raw = torch.load(latest, map_location="cpu", weights_only=False)
    assert "ema_state_dict" in latest_raw
    assert latest_raw["hyperparams"]["ema_decay"] == pytest.approx(0.99)


def test_train_curriculum_16x30_init_from_9x9_and_train_every_amp(tmp_path: Path) -> None:
    cfg_9 = _write_test_config(
        tmp_path,
        name="src_9x9.yaml",
        rows=9,
        cols=9,
        num_mines=10,
        episodes=3,
        eval_every=3,
        eval_games=2,
        checkpoint_every=3,
        tensorboard=False,
    )
    main(["--config", str(cfg_9), "--device", "cpu", "--run-name", "src_9x9"])
    init_9x9 = tmp_path / "checkpoints" / "best_9x9.pt"

    cfg_16x30 = _write_test_config(
        tmp_path,
        name="board_16x30.yaml",
        rows=16,
        cols=30,
        num_mines=99,
        episodes=4,
        eval_every=4,
        eval_games=2,
        checkpoint_every=4,
        tensorboard=False,
    )
    summary = main(
        [
            "--config",
            str(cfg_16x30),
            "--init-from",
            str(init_9x9),
            "--buffer-size",
            "256",
            "--min-buffer-size",
            "8",
            "--train-every",
            "4",
            "--amp",
            "--ema-decay",
            "0.99",
            "--mine-sample-ratio",
            "0.15",
            "--device",
            "cpu",
            "--run-name",
            "curriculum_16x30",
        ]
    )

    ckpt_dir = tmp_path / "checkpoints"
    assert (ckpt_dir / "best_16x30.pt").is_file()
    assert (ckpt_dir / "curriculum_16x30_best.pt").is_file()
    assert (ckpt_dir / "curriculum_16x30_latest.pt").is_file()
    assert summary["last_episode"] == 4

    latest_raw = torch.load(
        ckpt_dir / "curriculum_16x30_latest.pt", map_location="cpu", weights_only=False
    )
    assert latest_raw["metadata"]["train_every"] == 4
    assert latest_raw["metadata"]["use_amp"] is False  # CPU safely disables AMP
    assert latest_raw["metadata"]["board"] == {"rows": 16, "cols": 30, "num_mines": 99}

    with summary["csv_path"].open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 2
    assert all(math.isfinite(float(x)) for x in rows[1])


def test_train_v2_resnet_12ch_curriculum_and_tta_evaluate(tmp_path: Path) -> None:
    from src.evaluate import main as eval_main

    cfg_v2_9 = _write_test_config(
        tmp_path,
        name="v2_9x9.yaml",
        rows=9,
        cols=9,
        num_mines=10,
        episodes=3,
        eval_every=3,
        eval_games=2,
        checkpoint_every=3,
        tensorboard=False,
    )
    raw_9 = yaml.safe_load(cfg_v2_9.read_text(encoding="utf-8"))
    raw_9["model"] = {"arch": "resnet", "in_channels": 12, "hidden_channels": 16, "num_layers": 2}
    cfg_v2_9.write_text(yaml.safe_dump(raw_9, sort_keys=False), encoding="utf-8")

    main(["--config", str(cfg_v2_9), "--device", "cpu", "--run-name", "v2_9x9"])
    ckpt_9 = tmp_path / "checkpoints" / "v2_9x9_best.pt"
    assert ckpt_9.is_file()

    cfg_v2_30 = _write_test_config(
        tmp_path,
        name="v2_16x30.yaml",
        rows=16,
        cols=30,
        num_mines=99,
        episodes=3,
        eval_every=3,
        eval_games=2,
        checkpoint_every=3,
        tensorboard=False,
    )
    raw_30 = yaml.safe_load(cfg_v2_30.read_text(encoding="utf-8"))
    raw_30["model"] = {"arch": "resnet", "in_channels": 12, "hidden_channels": 16, "num_layers": 2}
    cfg_v2_30.write_text(yaml.safe_dump(raw_30, sort_keys=False), encoding="utf-8")

    summary = main(
        [
            "--config",
            str(cfg_v2_30),
            "--init-from",
            str(ckpt_9),
            "--train-every",
            "4",
            "--device",
            "cpu",
            "--run-name",
            "v2_16x30",
        ]
    )
    assert summary["last_episode"] == 3
    ckpt_30 = tmp_path / "checkpoints" / "v2_16x30_best.pt"
    assert ckpt_30.is_file()

    eval_res = eval_main(
        [
            "--agent",
            str(ckpt_30),
            "--boards",
            "9x9",
            "16x30",
            "--games",
            "2",
            "--device",
            "cpu",
            "--tta",
        ]
    )
    assert [r["board"] for r in eval_res] == ["9x9", "16x30"]
    assert all(math.isfinite(r["win_rate"]) for r in eval_res)
