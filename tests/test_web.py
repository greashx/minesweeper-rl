"""Comprehensive API and GameSession tests for the Phase 1.5 live web debugger."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.web.game_session import GameSession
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


def test_error_handling_for_invalid_inputs_and_phase4_hook(tmp_path: Path) -> None:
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

    # Existing .pt checkpoint hits Phase 4 NotImplementedError hook -> 501
    stub_pt = client.post(
        "/api/new-game", json={"model_path": "checkpoints/dummy.pt"}
    )
    assert stub_pt.status_code == 501
