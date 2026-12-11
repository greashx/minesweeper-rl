"""FastAPI web debugger server exposing REST endpoints and static Win95 UI."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.web.game_session import DEFAULT_CHECKPOINTS_DIR, GameSession

STATIC_DIR = Path(__file__).resolve().parent / "static"


class NewGameRequest(BaseModel):
    rows: int | None = None
    cols: int | None = None
    mines: int | None = None
    seed: int | None = None
    model_path: str | None = None


class StepAIRequest(BaseModel):
    epsilon: float = Field(default=0.0, ge=0.0, le=1.0)


class StepHumanRequest(BaseModel):
    row: int
    col: int


class FindLossRequest(BaseModel):
    max_episodes: int = Field(default=200, ge=1)


def _run_session_call(lock: threading.Lock, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Execute a session operation under lock and translate domain errors to HTTP codes."""
    try:
        with lock:
            return fn()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(checkpoints_dir: Path | None = None) -> FastAPI:
    """Construct the FastAPI application with an isolated GameSession and lock."""
    ckpt_dir = (
        Path(checkpoints_dir)
        if checkpoints_dir is not None
        else DEFAULT_CHECKPOINTS_DIR
    )
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Minesweeper RL Web Debugger")
    session = GameSession(checkpoints_dir=ckpt_dir)
    session_lock = threading.Lock()

    app.state.session = session
    app.state.session_lock = session_lock
    app.state.checkpoints_dir = ckpt_dir

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_model=None)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/checkpoints")
    def list_checkpoints() -> dict[str, list[str]]:
        pt_files = (
            [f"checkpoints/{p.name}" for p in sorted(ckpt_dir.glob("*.pt"))]
            if ckpt_dir.exists()
            else []
        )
        return {"models": ["heuristic", "random", *pt_files]}

    @app.post("/api/new-game")
    def new_game(req: NewGameRequest | None = Body(default=None)) -> dict[str, Any]:
        payload = req or NewGameRequest()
        return _run_session_call(
            session_lock,
            lambda: session.new_game(
                rows=payload.rows,
                cols=payload.cols,
                mines=payload.mines,
                seed=payload.seed,
                model_path=payload.model_path,
            ),
        )

    @app.post("/api/step/ai")
    def step_ai(req: StepAIRequest | None = Body(default=None)) -> dict[str, Any]:
        payload = req or StepAIRequest()
        return _run_session_call(
            session_lock,
            lambda: session.step_ai(epsilon=payload.epsilon),
        )

    @app.post("/api/step/human")
    def step_human(req: StepHumanRequest) -> dict[str, Any]:
        return _run_session_call(
            session_lock,
            lambda: session.step_human(row=req.row, col=req.col),
        )

    @app.post("/api/history/undo")
    def history_undo() -> dict[str, Any]:
        return _run_session_call(session_lock, session.undo)

    @app.post("/api/find-loss")
    def find_loss(req: FindLossRequest | None = Body(default=None)) -> dict[str, Any]:
        payload = req or FindLossRequest()
        return _run_session_call(
            session_lock,
            lambda: session.find_loss(max_episodes=payload.max_episodes),
        )

    return app


app = create_app()
