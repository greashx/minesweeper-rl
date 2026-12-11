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
