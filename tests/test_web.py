"""Comprehensive API and GameSession tests for the Phase 1.5 live web debugger."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.web.game_session import (
    GameSession,
    clear_checkpoint_cache,
    load_checkpoint_evaluator,
)
from src.web.server import app, create_app

REQUIRED_PAYLOAD_KEYS = {
    "rows",
    "cols",
    "mines_total",
    "step",
    "status",
    "reward",
    "model",
    "board",
    "mines",
    "q_values",
    "action_mask",
    "last_action",
    "fatal_action",
    "top_k",
    "metrics",
    "can_undo",
}


def _assert_valid_payload(payload: dict, expected_rows: int, expected_cols: int) -> None:
    assert REQUIRED_PAYLOAD_KEYS.issubset(payload.keys())
    assert payload["rows"] == expected_rows
    assert payload["cols"] == expected_cols
    assert len(payload["board"]) == expected_rows
    assert len(payload["mines"]) == expected_rows
    assert len(payload["q_values"]) == expected_rows
    assert len(payload["action_mask"]) == expected_rows
    for r in range(expected_rows):
        assert len(payload["board"][r]) == expected_cols
        assert len(payload["mines"][r]) == expected_cols
        assert len(payload["q_values"][r]) == expected_cols
        assert len(payload["action_mask"][r]) == expected_cols
    assert set(payload["metrics"].keys()) == {"safe_cleared", "safe_total"}
    assert isinstance(payload["can_undo"], bool)


def test_torch_not_imported_in_phase_1_5() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, src.web.game_session, src.web.server; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_index_static_and_checkpoints_routes(tmp_path: Path) -> None:
    client = TestClient(app)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "text/html" in res_html.headers["content-type"]
    assert "Minesweeper RL" in res_html.text

    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    res_ckpts = client.get("/api/checkpoints")
    assert res_ckpts.status_code == 200
    models = res_ckpts.json()["models"]
    assert "heuristic" in models
    assert "random" in models

    # Verify sorted .pt discovery in a temporary checkpoints directory
    (tmp_path / "z_last.pt").write_bytes(b"placeholder")
    (tmp_path / "a_first.pt").write_bytes(b"placeholder")
    (tmp_path / "ignore.txt").write_text("not a pt", encoding="utf-8")
    custom_client = TestClient(create_app(checkpoints_dir=tmp_path))
    custom_models = custom_client.get("/api/checkpoints").json()["models"]
    assert custom_models == [
        "heuristic",
        "random",
        "checkpoints/a_first.pt",
        "checkpoints/z_last.pt",
    ]


@pytest.mark.parametrize(
    ("rows", "cols", "mines"),
    [
        (6, 6, 5),
        (9, 9, 10),
        (16, 16, 40),
        (16, 30, 99),
    ],
)
def test_new_game_board_presets_and_schema(rows: int, cols: int, mines: int) -> None:
    client = TestClient(create_app())
    res = client.post(
        "/api/new-game",
        json={"rows": rows, "cols": cols, "mines": mines, "seed": 42, "model_path": "heuristic"},
    )
    assert res.status_code == 200
    data = res.json()
    _assert_valid_payload(data, rows, cols)
    assert data["mines_total"] == mines
    assert data["step"] == 0
    assert data["status"] == "playing"
    assert data["model"] == "heuristic"
    assert data["can_undo"] is False
    assert data["metrics"]["safe_cleared"] == 0
    assert data["metrics"]["safe_total"] == rows * cols - mines
    assert len(data["top_k"]) == 3


def test_step_ai_human_and_undo_preserve_exact_state() -> None:
    client = TestClient(create_app())
    s0 = client.post(
        "/api/new-game",
        json={"rows": 6, "cols": 6, "mines": 5, "seed": 123, "model_path": "heuristic"},
    ).json()
    assert s0["step"] == 0
    assert s0["can_undo"] is False

    # Human move 1 (safe 3x3 opening)
    s1 = client.post("/api/step/human", json={"row": 2, "col": 2}).json()
    _assert_valid_payload(s1, 6, 6)
    assert s1["step"] == 1
    assert s1["last_action"]["row"] == 2
    assert s1["last_action"]["col"] == 2
    assert s1["can_undo"] is True
    assert s1["metrics"]["safe_cleared"] > 0

    # AI move 2
    s2 = client.post("/api/step/ai", json={"epsilon": 0.0}).json()
    _assert_valid_payload(s2, 6, 6)
    assert s2["step"] == 2
    assert s2["can_undo"] is True
    assert s2["last_action"] is not None

    # Undo back to s1 -> exact match
    u1 = client.post("/api/history/undo").json()
    assert u1 == s1

    # Undo back to s0 -> exact match
    u0 = client.post("/api/history/undo").json()
    assert u0 == s0

    # Undo on empty history is a clean no-op
    u0_again = client.post("/api/history/undo").json()
    assert u0_again == s0


def test_undo_mine_hit_and_recomputed_neighbor_counts() -> None:
    local_app = create_app()
    session: GameSession = local_app.state.session
    client = TestClient(local_app)

    client.post(
        "/api/new-game",
        json={"rows": 4, "cols": 4, "mines": 2, "seed": 0, "model_path": "heuristic"},
    )
    mines = np.zeros((4, 4), dtype=np.bool_)
    mines[0, 1] = True
    mines[3, 3] = True
    session.env.set_mines(mines)

    # Move 1 on safe cell (0, 0) -> clue should be 1
    s1 = client.post("/api/step/human", json={"row": 0, "col": 0}).json()
    assert s1["status"] == "playing"
    assert s1["board"][0][0] == 1

    # Move 2 hits mine at (0, 1)
    s2 = client.post("/api/step/human", json={"row": 0, "col": 1}).json()
    assert s2["status"] == "lost"
    assert s2["reward"] == pytest.approx(-1.0)
    assert s2["q_values"][1][1] is None
    assert s2["top_k"] == []

    # Undo mine hit -> restores exact playing state at step 1
    u1 = client.post("/api/history/undo").json()
    assert u1 == s1
    assert u1["status"] == "playing"

    # Clicking safe cell (1, 0) after undo reveals accurate clue=1
    s_safe = client.post("/api/step/human", json={"row": 1, "col": 0}).json()
    assert s_safe["status"] == "playing"
    assert s_safe["board"][1][0] == 1


def test_find_loss_with_random_and_step_onto_fatal_action() -> None:
    client = TestClient(create_app())
    client.post(
        "/api/new-game",
        json={"rows": 6, "cols": 6, "mines": 5, "seed": 7, "model_path": "random"},
    )

    res = client.post("/api/find-loss", json={"max_episodes": 200})
    assert res.status_code == 200
    pre_fatal = res.json()
    _assert_valid_payload(pre_fatal, 6, 6)

    assert pre_fatal["found_loss"] is True
    assert 1 <= pre_fatal["episodes_searched"] <= 200
    assert pre_fatal["status"] == "playing"
    fatal = pre_fatal["fatal_action"]
    assert fatal is not None
    fr, fc = fatal["row"], fatal["col"]
    assert pre_fatal["board"][fr][fc] == -1
    assert pre_fatal["mines"][fr][fc] == 1

    # Stepping onto fatal_action must hit the mine and lose
    after_fatal = client.post("/api/step/human", json={"row": fr, "col": fc}).json()
    assert after_fatal["status"] == "lost"
    assert after_fatal["reward"] == pytest.approx(-1.0)
    assert after_fatal["fatal_action"] is None

    # Undo recovers back to the playing state (with fatal_action preserved)
    undone = client.post("/api/history/undo").json()
    assert undone["status"] == "playing"
    assert undone["fatal_action"] == fatal


def test_find_loss_no_loss_preserves_session_intact() -> None:
    client = TestClient(create_app())
    client.post(
        "/api/new-game",
        json={"rows": 6, "cols": 6, "mines": 1, "seed": 99, "model_path": "heuristic"},
    )
    before = client.post("/api/step/human", json={"row": 0, "col": 0}).json()

    # With only 1 mine on 6x6 and 3x3 safe opening, SinglePointSolver wins reliably
    res = client.post("/api/find-loss", json={"max_episodes": 5})
    assert res.status_code == 200
    after = res.json()
    assert after["found_loss"] is False
    assert after["episodes_searched"] == 5

    # Every session field must remain identical to before find_loss
    for key in REQUIRED_PAYLOAD_KEYS:
        assert after[key] == before[key]


def test_error_handling_for_invalid_inputs_and_corrupt_checkpoint(tmp_path: Path) -> None:
    (tmp_path / "dummy.pt").write_bytes(b"stub")
    client = TestClient(create_app(checkpoints_dir=tmp_path))

    # Out-of-bounds human click -> 400
    bad_click = client.post("/api/step/human", json={"row": 99, "col": 0})
    assert bad_click.status_code == 400

    # Invalid board geometry -> 400
    bad_board = client.post(
        "/api/new-game", json={"rows": 1, "cols": 5, "mines": 1}
    )
    assert bad_board.status_code == 400

    # Unknown model -> 400
    bad_model = client.post("/api/new-game", json={"model_path": "unknown_solver"})
    assert bad_model.status_code == 400

    # Missing .pt checkpoint -> 404
    missing_pt = client.post(
        "/api/new-game", json={"model_path": "checkpoints/missing.pt"}
    )
    assert missing_pt.status_code == 404

    # Corrupt .pt checkpoint -> 400
    stub_pt = client.post(
        "/api/new-game", json={"model_path": "checkpoints/dummy.pt"}
    )
    assert stub_pt.status_code == 400


def test_checkpoint_discovery_inference_resizing_and_find_loss(tmp_path: Path) -> None:
    import torch
    from src.agent import DDQNAgent

    clear_checkpoint_cache()
    torch.manual_seed(11)
    agent = DDQNAgent(hidden_channels=16, num_layers=2, device="cpu")
    ckpt_path = tmp_path / "test_6x6.pt"
    agent.save_checkpoint(
        ckpt_path,
        metadata={"run_name": "test_web", "episode": 5, "board": {"rows": 6, "cols": 6, "num_mines": 5}},
    )

    client = TestClient(create_app(checkpoints_dir=tmp_path))
    models = client.get("/api/checkpoints").json()["models"]
    assert "checkpoints/test_6x6.pt" in models

    # Load .pt checkpoint on 6x6
    s0 = client.post(
        "/api/new-game",
        json={"rows": 6, "cols": 6, "mines": 5, "seed": 42, "model_path": "checkpoints/test_6x6.pt"},
    )
    assert s0.status_code == 200
    data0 = s0.json()
    _assert_valid_payload(data0, 6, 6)
    assert data0["model"] == "checkpoints/test_6x6.pt"
    assert len(data0["top_k"]) == 3
    top_scores = [item["q_value"] for item in data0["top_k"]]
    assert top_scores == sorted(top_scores, reverse=True)
    for r in range(6):
        for c in range(6):
            assert isinstance(data0["q_values"][r][c], float)
            assert math.isfinite(data0["q_values"][r][c])

    # Human step + AI step + Undo with .pt checkpoint
    s1 = client.post("/api/step/human", json={"row": 2, "col": 2}).json()
    _assert_valid_payload(s1, 6, 6)
    assert s1["step"] == 1
    for r in range(6):
        for c in range(6):
            if s1["board"][r][c] != -1:
                assert s1["q_values"][r][c] is None
            elif s1["status"] == "playing":
                assert isinstance(s1["q_values"][r][c], float)

    s2 = client.post("/api/step/ai", json={"epsilon": 0.0}).json()
    _assert_valid_payload(s2, 6, 6)
    assert s2["step"] == 2
    assert client.post("/api/history/undo").json() == s1

    # Zero-shot live resizing to 16x16 and 16x30 using the same 6x6 checkpoint
    for rows, cols, mines in ((16, 16, 40), (16, 30, 99)):
        resized = client.post(
            "/api/new-game",
            json={
                "rows": rows,
                "cols": cols,
                "mines": mines,
                "seed": 7,
                "model_path": "checkpoints/test_6x6.pt",
            },
        )
        assert resized.status_code == 200
        rdata = resized.json()
        _assert_valid_payload(rdata, rows, cols)
        assert rdata["mines_total"] == mines
        assert len(rdata["top_k"]) == 3
        assert isinstance(rdata["q_values"][0][0], float)
        assert math.isfinite(rdata["q_values"][0][0])

    # Find Next Loss on 6x6 with .pt checkpoint stops 1 move before fatal click
    client.post(
        "/api/new-game",
        json={"rows": 6, "cols": 6, "mines": 5, "seed": 19, "model_path": "checkpoints/test_6x6.pt"},
    )
    loss_res = client.post("/api/find-loss", json={"max_episodes": 200})
    assert loss_res.status_code == 200
    pre_fatal = loss_res.json()
    _assert_valid_payload(pre_fatal, 6, 6)
    assert pre_fatal["found_loss"] is True
    assert pre_fatal["status"] == "playing"
    fatal = pre_fatal["fatal_action"]
    assert fatal is not None
    fr, fc = fatal["row"], fatal["col"]
    assert pre_fatal["board"][fr][fc] == -1
    assert pre_fatal["mines"][fr][fc] == 1

    # Next AI step deterministically hits the exact fatal mine
    after = client.post("/api/step/ai", json={"epsilon": 0.0}).json()
    assert after["status"] == "lost"
    assert after["last_action"]["row"] == fr
    assert after["last_action"]["col"] == fc


def test_checkpoint_hot_reload_cache_by_mtime(tmp_path: Path) -> None:
    import torch
    from src.agent import DDQNAgent

    clear_checkpoint_cache()
    torch.manual_seed(1)
    ckpt = tmp_path / "live.pt"

    agent_a = DDQNAgent(hidden_channels=16, num_layers=2, device="cpu")
    with torch.no_grad():
        agent_a.online_net.head.bias.fill_(0.0)
    agent_a.save_checkpoint(ckpt, metadata={"version": 1})

    ev1 = load_checkpoint_evaluator(ckpt)
    ev2 = load_checkpoint_evaluator(ckpt)
    assert ev1 is ev2

    board = np.full((6, 6), -1, dtype=np.int8)
    mask = np.ones((36,), dtype=np.int8)
    q_before = float(ev1.score_actions(board, mask)[0, 0])

    # Overwrite checkpoint with shifted head bias and bumped mtime
    stat_before = ckpt.stat()
    agent_b = DDQNAgent(hidden_channels=16, num_layers=2, device="cpu")
    agent_b.online_net.load_state_dict(agent_a.online_net.state_dict())
    with torch.no_grad():
        agent_b.online_net.head.bias.fill_(5.0)
    agent_b.save_checkpoint(ckpt, metadata={"version": 2})
    os.utime(ckpt, (stat_before.st_atime + 2, stat_before.st_mtime + 2))

    ev3 = load_checkpoint_evaluator(ckpt)
    assert ev3 is not ev1
    q_after = float(ev3.score_actions(board, mask)[0, 0])
    assert q_after == pytest.approx(q_before + 5.0, abs=1e-4)

    # Active GameSession hot-reloads on next step without restarting
    session = GameSession(rows=6, cols=6, num_mines=5, seed=3, model_path="checkpoints/live.pt", checkpoints_dir=tmp_path)
    stat_mid = ckpt.stat()
    with torch.no_grad():
        agent_b.online_net.head.bias.fill_(-4.0)
    agent_b.save_checkpoint(ckpt, metadata={"version": 3})
    os.utime(ckpt, (stat_mid.st_atime + 2, stat_mid.st_mtime + 2))

    payload = session.step_human(2, 2)
    hidden_qs = [
        payload["q_values"][r][c]
        for r in range(6)
        for c in range(6)
        if payload["q_values"][r][c] is not None
    ]
    assert hidden_qs
    assert max(hidden_qs) < -2.0
