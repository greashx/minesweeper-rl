"""Fixed-seed multi-board evaluation harness for Minesweeper agents."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import time
from typing import Any

import numpy as np

from src.env.minesweeper_env import MinesweeperEnv
from src.env.solvers import RandomValidSolver, SinglePointSolver

BOARD_PRESETS: dict[str, tuple[int, int, int]] = {
    "6x6": (6, 6, 5),
    "9x9": (9, 9, 10),
    "16x16": (16, 16, 40),
    "16x30": (16, 30, 99),
}


def evaluate_agent(
    agent_fn: Callable[[np.ndarray, dict[str, Any]], int],
    rows: int,
    cols: int,
    num_mines: int,
    num_games: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate an agent deterministically across `num_games` fixed-seed episodes."""
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    env = MinesweeperEnv(rows=rows, cols=cols, num_mines=num_mines)
    wins = 0
    total_steps = 0
    safe_cleared_pcts: list[float] = []
    post_first_moves = 0
    frontier_moves = 0
    max_steps = rows * cols * 2

    start_time = time.perf_counter()
    for game_idx in range(num_games):
        obs, info = env.reset(seed=seed + game_idx)
        terminated = False
        truncated = False
        move_idx = 0

        while not (terminated or truncated) and move_idx < max_steps:
            action = int(agent_fn(obs, info))
            obs, _, terminated, truncated, info = env.step(action)
            total_steps += 1
            if not info.get("invalid_action", False):
                if move_idx >= 1:
                    post_first_moves += 1
                    if info.get("was_frontier", False):
                        frontier_moves += 1
                move_idx += 1

        if info["status"] == "won":
            wins += 1
        safe_total = max(1, int(info["safe_total"]))
        safe_cleared_pcts.append(100.0 * float(info["safe_cleared"]) / float(safe_total))

    elapsed_sec = max(time.perf_counter() - start_time, 1e-9)
    win_rate = 100.0 * float(wins) / float(num_games)
    mean_safe_cleared_pct = float(np.mean(safe_cleared_pcts))
    frontier_click_ratio = (
        100.0 * float(frontier_moves) / float(post_first_moves)
        if post_first_moves > 0
        else 0.0
    )
    steps_per_sec = float(total_steps) / elapsed_sec

    return {
        "win_rate": win_rate,
        "mean_safe_cleared_pct": mean_safe_cleared_pct,
        "frontier_click_ratio": frontier_click_ratio,
        "steps_per_sec": steps_per_sec,
        "games": num_games,
        "wins": wins,
        "total_steps": total_steps,
        "elapsed_sec": elapsed_sec,
        "rows": rows,
        "cols": cols,
        "num_mines": num_mines,
        "seed": seed,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a Minesweeper agent on fixed-seed boards."
    )
    parser.add_argument(
        "--agent",
        required=True,
        choices=["random", "heuristic"],
        help="Baseline agent to evaluate.",
    )
    parser.add_argument(
        "--board",
        default="9x9",
        choices=sorted(BOARD_PRESETS.keys()),
        help="Board preset to evaluate on (default: 9x9).",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=500,
        help="Number of fixed-seed games to run (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed (default: 42).",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    rows, cols, num_mines = BOARD_PRESETS[args.board]

    if args.agent == "random":
        solver = RandomValidSolver(seed=args.seed)
    else:
        solver = SinglePointSolver(seed=args.seed)

    metrics = evaluate_agent(
        agent_fn=solver,
        rows=rows,
        cols=cols,
        num_mines=num_mines,
        num_games=args.games,
        seed=args.seed,
    )

    print(
        f"Agent: {args.agent} | Board: {args.board} ({rows}x{cols}, {num_mines} mines) "
        f"| Games: {metrics['games']} | Seed: {metrics['seed']}"
    )
    print(
        f"  win_rate:              {metrics['win_rate']:.2f}% ({metrics['wins']}/{metrics['games']})"
    )
    print(f"  mean_safe_cleared_pct: {metrics['mean_safe_cleared_pct']:.2f}%")
    print(f"  frontier_click_ratio:  {metrics['frontier_click_ratio']:.2f}%")
    print(
        f"  steps_per_sec:         {metrics['steps_per_sec']:.1f} "
        f"({metrics['total_steps']} steps in {metrics['elapsed_sec']:.2f}s)"
    )


if __name__ == "__main__":
    main()
