"""Fixed-seed multi-board evaluation harness for Minesweeper agents."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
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

BOARD_ORDER: tuple[str, ...] = ("6x6", "9x9", "16x16", "16x30")


def evaluate_agent(
    agent_fn: Callable[[np.ndarray, dict[str, Any]], int],
    rows: int,
    cols: int,
    num_mines: int,
    num_games: int = 500,
    seed: int = 42,
    *,
    include_mine_density: bool | None = None,
) -> dict[str, Any]:
    """Evaluate an agent deterministically across `num_games` fixed-seed episodes."""
    if num_games <= 0:
        raise ValueError(f"num_games must be positive, got {num_games}")

    use_density = (
        bool(include_mine_density)
        if include_mine_density is not None
        else bool(getattr(agent_fn, "include_mine_density", False))
    )
    env = MinesweeperEnv(
        rows=rows,
        cols=cols,
        num_mines=num_mines,
        include_mine_density=use_density,
    )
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


def load_checkpoint_policy(
    checkpoint_path: str | Path,
    device: str = "auto",
    *,
    tta: bool = False,
) -> tuple[Callable[[np.ndarray, dict[str, Any]], int], dict[str, Any]]:
    """Lazily load a ``.pt`` checkpoint into a greedy ``DDQNAgent`` policy and metadata."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    import torch

    from src.agent import DDQNAgent

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = raw.get("config") or {}
    in_channels = int(model_cfg.get("in_channels", 11))
    agent = DDQNAgent(
        in_channels=in_channels,
        hidden_channels=int(model_cfg.get("hidden_channels", 128)),
        num_layers=int(model_cfg.get("num_layers", 5)),
        arch=str(model_cfg.get("arch", "fcn")),
        dual_head=bool(model_cfg.get("dual_head", False)),
        safe_threshold=float(model_cfg.get("safe_threshold", 0.99)),
        win_alpha=float(model_cfg.get("win_alpha", 0.35)),
        device=device,
    )
    metadata = agent.load_checkpoint(ckpt_path, weights_only=True)
    agent.online_net.eval()

    def greedy_policy(obs: np.ndarray, info: dict[str, Any]) -> int:
        return agent.select_action(obs, info["action_mask"], epsilon=0.0, tta=tta)

    greedy_policy.include_mine_density = in_channels == 12  # type: ignore[attr-defined]
    return greedy_policy, metadata


def load_checkpoint_agent(
    checkpoint_path: str | Path,
    device: str = "auto",
    *,
    tta: bool = False,
) -> Callable[[np.ndarray, dict[str, Any]], int]:
    """Lazily load a ``.pt`` checkpoint into a greedy evaluation callable."""
    policy, _ = load_checkpoint_policy(checkpoint_path, device=device, tta=tta)
    return policy


def _resolve_agent(
    agent_spec: str | Path,
    *,
    seed: int = 42,
    device: str = "auto",
    tta: bool = False,
) -> tuple[str, Callable[[np.ndarray, dict[str, Any]], int]]:
    spec_str = str(agent_spec)
    if spec_str == "random":
        return "random", RandomValidSolver(seed=seed)
    if spec_str == "heuristic":
        return "heuristic", SinglePointSolver(seed=seed)

    ckpt_path = Path(agent_spec)
    if ckpt_path.suffix != ".pt" and not ckpt_path.is_file():
        raise ValueError(
            f"Unknown agent {spec_str!r}: expected 'random', 'heuristic', or a .pt checkpoint path."
        )
    agent_fn = load_checkpoint_agent(ckpt_path, device=device, tta=tta)
    label = f"{ckpt_path.name} [TTA]" if tta else ckpt_path.name
    return label, agent_fn


def run_zero_shot_suite(
    agent_spec: str | Path,
    num_games: int = 500,
    seed: int = 42,
    device: str = "auto",
    boards: tuple[str, ...] | list[str] = BOARD_ORDER,
    *,
    tta: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate an agent alongside ``heuristic`` and ``random`` baselines across boards."""
    agent_label, agent_fn = _resolve_agent(agent_spec, seed=seed, device=device, tta=tta)
    suite: dict[str, dict[str, dict[str, Any]]] = {}

    for board_name in boards:
        rows, cols, num_mines = BOARD_PRESETS[board_name]
        agents: dict[str, Callable[[np.ndarray, dict[str, Any]], int]] = {
            agent_label: agent_fn,
        }
        if "heuristic" not in agents:
            agents["heuristic"] = SinglePointSolver(seed=seed)
        if "random" not in agents:
            agents["random"] = RandomValidSolver(seed=seed)

        board_results: dict[str, dict[str, Any]] = {}
        for label, fn in agents.items():
            metrics = evaluate_agent(
                agent_fn=fn,
                rows=rows,
                cols=cols,
                num_mines=num_mines,
                num_games=num_games,
                seed=seed,
            )
            metrics["board"] = board_name
            board_results[label] = metrics
        suite[board_name] = board_results

    return suite


def format_zero_shot_table(
    suite: dict[str, dict[str, dict[str, Any]]],
    *,
    agent_label: str,
    num_games: int,
    seed: int,
) -> str:
    """Format a multi-board zero-shot suite comparison table."""
    lines = [
        f"Zero-Shot Transfer Suite | Agent: {agent_label} | Games/board: {num_games} | Seed: {seed}",
        (
            f"{'Board':<8} {'Agent':<22} {'Win Rate':>14} "
            f"{'Safe Cleared':>14} {'Frontier':>10} {'Steps/s':>10}"
        ),
        "-" * 83,
    ]
    for board_name, agent_map in suite.items():
        for label, m in agent_map.items():
            win_col = f"{m['win_rate']:.2f}% ({m['wins']})"
            lines.append(
                f"{board_name:<8} {label:<22} {win_col:>14} "
                f"{m['mean_safe_cleared_pct']:>13.2f}% "
                f"{m['frontier_click_ratio']:>9.2f}% "
                f"{m['steps_per_sec']:>10.1f}"
            )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a Minesweeper baseline or .pt checkpoint on fixed-seed boards."
    )
    parser.add_argument(
        "--agent",
        required=True,
        help="Baseline ('random', 'heuristic') or path to a .pt checkpoint.",
    )
    parser.add_argument(
        "--board",
        default="9x9",
        choices=sorted(BOARD_PRESETS.keys()),
        help="Single board preset to evaluate on (default: 9x9).",
    )
    parser.add_argument(
        "--boards",
        nargs="+",
        default=None,
        choices=sorted(BOARD_PRESETS.keys()),
        help="Optional list of board presets (e.g., --boards 9x9 16x16 16x30).",
    )
    parser.add_argument(
        "--zero-shot-suite",
        action="store_true",
        help="Evaluate across all presets (6x6, 9x9, 16x16, 16x30) against baselines.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Optional custom board row count (must be paired with --cols and --mines).",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Optional custom board column count (must be paired with --rows and --mines).",
    )
    parser.add_argument(
        "--mines",
        type=int,
        default=None,
        help="Optional custom board mine count (must be paired with --rows and --cols).",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1000,
        help="Number of fixed-seed games per board (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed (default: 42).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device for .pt checkpoints (default: auto).",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Average Q-values over D4 board symmetries at inference time (Test-Time Augmentation).",
    )
    return parser


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.zero_shot_suite:
        agent_label, _ = _resolve_agent(
            args.agent, seed=args.seed, device=args.device, tta=args.tta
        )
        boards = list(dict.fromkeys(args.boards)) if args.boards else list(BOARD_ORDER)
        suite = run_zero_shot_suite(
            args.agent,
            num_games=args.games,
            seed=args.seed,
            device=args.device,
            boards=boards,
            tta=args.tta,
        )
        print(
            format_zero_shot_table(
                suite,
                agent_label=agent_label,
                num_games=args.games,
                seed=args.seed,
            )
        )
        return [
            {**metrics, "agent": label}
            for board_map in suite.values()
            for label, metrics in board_map.items()
        ]

    custom_dims = (args.rows, args.cols, args.mines)
    if any(v is not None for v in custom_dims):
        if not all(v is not None for v in custom_dims):
            parser.error("--rows, --cols, and --mines must all be specified together")
        board_specs: list[tuple[str, int, int, int]] = [
            (f"{args.rows}x{args.cols}", int(args.rows), int(args.cols), int(args.mines))
        ]
    else:
        target_boards = list(dict.fromkeys(args.boards)) if args.boards else [args.board]
        board_specs = [(b, *BOARD_PRESETS[b]) for b in target_boards]

    agent_label, agent_fn = _resolve_agent(
        args.agent, seed=args.seed, device=args.device, tta=args.tta
    )

    results: list[dict[str, Any]] = []
    for board_name, rows, cols, num_mines in board_specs:
        metrics = evaluate_agent(
            agent_fn=agent_fn,
            rows=rows,
            cols=cols,
            num_mines=num_mines,
            num_games=args.games,
            seed=args.seed,
        )
        metrics["board"] = board_name
        results.append(metrics)

    if len(results) == 1:
        m = results[0]
        b = m["board"]
        print(
            f"Agent: {agent_label} | Board: {b} ({m['rows']}x{m['cols']}, {m['num_mines']} mines) "
            f"| Games: {m['games']} | Seed: {m['seed']}"
        )
        print(f"  win_rate:              {m['win_rate']:.2f}% ({m['wins']}/{m['games']})")
        print(f"  mean_safe_cleared_pct: {m['mean_safe_cleared_pct']:.2f}%")
        print(f"  frontier_click_ratio:  {m['frontier_click_ratio']:.2f}%")
        print(
            f"  steps_per_sec:         {m['steps_per_sec']:.1f} "
            f"({m['total_steps']} steps in {m['elapsed_sec']:.2f}s)"
        )
    else:
        print(f"Agent: {agent_label} | Games/board: {args.games} | Seed: {args.seed}")
        print(
            f"{'Board':<8} {'Mines':>5} {'Win Rate':>14} {'Safe Cleared':>14} {'Frontier':>10} {'Steps/s':>10}"
        )
        print("-" * 67)
        for m in results:
            win_col = f"{m['win_rate']:.2f}% ({m['wins']})"
            print(
                f"{m['board']:<8} {m['num_mines']:>5d} {win_col:>14} "
                f"{m['mean_safe_cleared_pct']:>13.2f}% "
                f"{m['frontier_click_ratio']:>9.2f}% "
                f"{m['steps_per_sec']:>10.1f}"
            )

    return results


if __name__ == "__main__":
    main()
