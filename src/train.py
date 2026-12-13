"""Headless DDQN training loop with dual CSV/TensorBoard logging and checkpointing."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import torch
import yaml

from src.agent import DDQNAgent, ReplayBuffer
from src.env import MinesweeperEnv
from src.evaluate import evaluate_agent

CSV_COLUMNS: list[str] = [
    "episode",
    "total_steps",
    "epsilon",
    "lr",
    "train_loss",
    "mean_q",
    "eval_win_rate",
    "eval_safe_cleared_pct",
    "eval_frontier_ratio",
    "elapsed_sec",
]

_REQUIRED_CONFIG_SECTIONS: tuple[str, ...] = (
    "board",
    "model",
    "training",
    "evaluation",
    "checkpointing",
    "logging",
)

_VALID_LR_SCHEDULES: tuple[str, ...] = ("plateau", "cosine")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML training configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")

    missing = [section for section in _REQUIRED_CONFIG_SECTIONS if section not in raw]
    if missing:
        raise ValueError(f"Missing required config sections in {path}: {missing}")

    return raw


def compute_epsilon(
    episode: int,
    eps_start: float,
    eps_end: float,
    eps_decay_episodes: int,
) -> float:
    """Compute linearly decayed epsilon for 1-based ``episode``."""
    if eps_decay_episodes <= 0:
        return float(eps_end)

    progress = max(0, int(episode) - 1) / float(eps_decay_episodes)
    fraction = min(1.0, max(0.0, progress))
    eps = float(eps_start) + fraction * (float(eps_end) - float(eps_start))
    low = min(float(eps_start), float(eps_end))
    high = max(float(eps_start), float(eps_end))
    return min(high, max(low, eps))


def _create_tb_writer(enabled: bool, tb_dir: Path, run_name: str) -> Any | None:
    """Create a TensorBoard SummaryWriter when enabled, falling back gracefully on error."""
    if not enabled:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter

        run_dir = tb_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        return SummaryWriter(log_dir=str(run_dir))
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"TensorBoard logging disabled (failed to initialize SummaryWriter: {exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def _seed_torch(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    lr_factor: float,
    lr_patience: int,
    lr_min: float,
    cosine_t_max: int,
) -> Any:
    if lr_schedule == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=lr_factor,
            patience=lr_patience,
            min_lr=lr_min,
        )
    if lr_schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(cosine_t_max)),
            eta_min=lr_min,
        )
    raise ValueError(
        f"Unsupported lr_schedule {lr_schedule!r}; expected one of {_VALID_LR_SCHEDULES}"
    )


def _scheduler_matches_state(lr_schedule: str, state: dict[str, Any]) -> bool:
    if lr_schedule == "plateau":
        return "patience" in state and "best" in state
    if lr_schedule == "cosine":
        return "T_max" in state and "eta_min" in state
    return False


def train(
    config: dict[str, Any],
    *,
    run_name: str | None = None,
    device: str = "auto",
    init_from: str | Path | None = None,
    resume: str | Path | None = None,
    finetune: bool | None = None,
    override_lr: bool = False,
    extra_episodes: int | None = None,
) -> dict[str, Any]:
    """Run headless DDQN training and return a summary of outputs and metrics."""
    if init_from is not None and resume is not None:
        raise ValueError("Cannot specify both init_from and resume simultaneously")

    board_cfg = config["board"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    eval_cfg = config["evaluation"]
    ckpt_cfg = config["checkpointing"]
    log_cfg = config["logging"]

    rows = int(board_cfg["rows"])
    cols = int(board_cfg["cols"])
    num_mines = int(board_cfg["num_mines"])

    in_channels = int(model_cfg.get("in_channels", 11))
    hidden_channels = int(model_cfg.get("hidden_channels", 128))
    num_layers = int(model_cfg.get("num_layers", 5))
    arch = str(model_cfg.get("arch", "fcn")).lower()
    include_mine_density = in_channels == 12

    configured_episodes = int(train_cfg["episodes"])
    seed = int(train_cfg.get("seed", 42))
    batch_size = int(train_cfg.get("batch_size", 128))
    buffer_size = int(train_cfg.get("buffer_size", 100_000))
    min_buffer_size = int(train_cfg.get("min_buffer_size", 1000))
    train_every = int(train_cfg.get("train_every", 1))
    gamma = float(train_cfg.get("gamma", 0.15))
    lr = float(train_cfg.get("lr", 1e-3))
    lr_min = float(train_cfg.get("lr_min", 1e-4))
    lr_schedule = str(train_cfg.get("lr_schedule", "plateau")).lower()
    if lr_schedule not in _VALID_LR_SCHEDULES:
        raise ValueError(
            f"Unsupported lr_schedule {lr_schedule!r}; expected one of {_VALID_LR_SCHEDULES}"
        )
    lr_patience = int(train_cfg.get("lr_patience", 5))
    lr_factor = float(train_cfg.get("lr_factor", 0.5))
    lr_gate_on_eps_floor = bool(train_cfg.get("lr_gate_on_eps_floor", True))
    tau = float(train_cfg.get("tau", 0.005))
    hard_sync_raw = train_cfg.get("hard_sync_every", None)
    hard_sync_every = int(hard_sync_raw) if hard_sync_raw is not None else None
    ema_decay_raw = train_cfg.get("ema_decay", None)
    ema_decay = (
        float(ema_decay_raw)
        if ema_decay_raw is not None and float(ema_decay_raw) > 0.0
        else None
    )
    mine_sample_ratio = float(train_cfg.get("mine_sample_ratio", 0.0))
    use_amp = bool(train_cfg.get("use_amp", False))
    eps_start = float(train_cfg.get("eps_start", 1.0))
    eps_end = float(train_cfg.get("eps_end", 0.01))
    eps_decay_episodes = int(train_cfg.get("eps_decay_episodes", max(1, configured_episodes)))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    is_finetune = bool(train_cfg.get("finetune", False)) if finetune is None else bool(finetune)

    eval_every = int(eval_cfg.get("eval_every", 500))
    eval_games = int(eval_cfg.get("eval_games", 500))
    eval_seed = int(eval_cfg.get("eval_seed", 42))

    checkpoint_dir = Path(ckpt_cfg.get("dir", "checkpoints"))
    checkpoint_every = int(ckpt_cfg.get("checkpoint_every", 2000))

    csv_dir = Path(log_cfg.get("csv_dir", "logs"))
    tb_enabled = bool(log_cfg.get("tensorboard", True))
    tb_dir = Path(log_cfg.get("tensorboard_dir", "runs"))

    _seed_torch(seed)
    action_rng = np.random.default_rng(seed)
    sample_rng = np.random.default_rng(seed + 1)

    env = MinesweeperEnv(
        rows=rows,
        cols=cols,
        num_mines=num_mines,
        include_mine_density=include_mine_density,
    )
    buffer = ReplayBuffer(
        capacity=buffer_size,
        rows=rows,
        cols=cols,
        num_mines=num_mines,
        include_mine_density=include_mine_density,
    )
    agent = DDQNAgent(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        lr=lr,
        gamma=gamma,
        tau=tau,
        grad_clip=grad_clip,
        hard_sync_every=hard_sync_every,
        ema_decay=ema_decay,
        use_amp=use_amp,
        arch=arch,
        device=device,
    )

    start_episode = 0
    total_steps = 0
    best_win_rate = -1.0
    elapsed_offset = 0.0
    current_epsilon = float(eps_start)
    loaded_scheduler_state: dict[str, Any] | None = None

    if init_from is not None:
        agent.load_checkpoint(init_from, weights_only=True)
    elif resume is not None:
        loaded_meta = agent.load_checkpoint(resume, weights_only=False)
        start_episode = int(loaded_meta.get("episode", 0))
        total_steps = int(loaded_meta.get("total_steps", 0))
        best_win_rate = float(loaded_meta.get("best_win_rate", -1.0))
        elapsed_offset = float(loaded_meta.get("elapsed_sec", 0.0))

        if is_finetune or override_lr:
            for pg in agent.optimizer.param_groups:
                pg["lr"] = lr
                pg["initial_lr"] = lr
        else:
            agent.lr = float(agent.optimizer.param_groups[0]["lr"])

        if is_finetune:
            current_epsilon = float(eps_start)
            if agent.ema_net is not None:
                agent.sync_ema_hard()
        else:
            current_epsilon = float(
                loaded_meta.get(
                    "epsilon",
                    compute_epsilon(max(1, start_episode), eps_start, eps_end, eps_decay_episodes),
                )
            )
            if not override_lr and isinstance(loaded_meta.get("scheduler_state_dict"), dict):
                loaded_scheduler_state = loaded_meta["scheduler_state_dict"]
            if run_name is None and "run_name" in loaded_meta:
                run_name = str(loaded_meta["run_name"])

    if resume is not None and is_finetune:
        run_episodes = int(extra_episodes) if extra_episodes is not None else configured_episodes
        target_episodes = start_episode + max(0, run_episodes)
    elif resume is not None and extra_episodes is not None:
        target_episodes = start_episode + max(0, int(extra_episodes))
    elif extra_episodes is not None:
        target_episodes = max(0, int(extra_episodes))
    else:
        target_episodes = configured_episodes

    cosine_t_max = max(1, target_episodes - start_episode)
    scheduler = _build_scheduler(
        agent.optimizer,
        lr_schedule=lr_schedule,
        lr_factor=lr_factor,
        lr_patience=lr_patience,
        lr_min=lr_min,
        cosine_t_max=cosine_t_max,
    )
    if loaded_scheduler_state is not None and _scheduler_matches_state(
        lr_schedule, loaded_scheduler_state
    ):
        scheduler.load_state_dict(loaded_scheduler_state)

    default_prefix = "finetune" if (resume is not None and is_finetune) else "ddqn"
    resolved_run_name = (
        run_name or f"{default_prefix}_{rows}x{cols}_{time.strftime('%Y%m%d_%H%M%S')}"
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / f"{resolved_run_name}.csv"
    append_csv = resume is not None and csv_path.is_file() and csv_path.stat().st_size > 0
    csv_file = csv_path.open("a" if append_csv else "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    if not append_csv:
        csv_writer.writerow(CSV_COLUMNS)
        csv_file.flush()

    writer = _create_tb_writer(tb_enabled, tb_dir, resolved_run_name)

    best_ckpt_path = checkpoint_dir / f"best_{rows}x{cols}.pt"
    run_best_ckpt_path = checkpoint_dir / f"{resolved_run_name}_best.pt"
    latest_ckpt_path = checkpoint_dir / f"{resolved_run_name}_latest.pt"

    def _build_metadata(
        episode_num: int,
        steps_count: int,
        eps_val: float,
        lr_val: float,
        best_wr: float,
        elapsed_val: float,
        *,
        weights_source: str = "online",
    ) -> dict[str, Any]:
        return {
            "run_name": resolved_run_name,
            "arch": arch,
            "episode": int(episode_num),
            "total_steps": int(steps_count),
            "epsilon": float(eps_val),
            "lr": float(lr_val),
            "lr_schedule": lr_schedule,
            "finetune": bool(is_finetune),
            "ema_decay": ema_decay,
            "mine_sample_ratio": mine_sample_ratio,
            "train_every": train_every,
            "use_amp": agent.use_amp,
            "weights_source": weights_source,
            "best_win_rate": float(best_wr),
            "elapsed_sec": float(elapsed_val),
            "board": {"rows": rows, "cols": cols, "num_mines": num_mines},
            "scheduler_state_dict": scheduler.state_dict(),
        }

    def greedy_policy(eval_obs: np.ndarray, eval_info: dict[str, Any]) -> int:
        return agent.select_action(
            eval_obs,
            eval_info["action_mask"],
            epsilon=0.0,
            use_ema=(agent.ema_net is not None),
        )

    start_time = time.perf_counter()
    last_episode = start_episode
    warmup_threshold = max(min_buffer_size, batch_size)
    warmup_completed = len(buffer) >= warmup_threshold
    window_losses: list[float] = []
    window_mean_qs: list[float] = []
    last_eval_metrics: dict[str, Any] | None = None
    tb_ep_interval = max(1, min(25, eval_every)) if eval_every > 0 else 25

    try:
        for episode in range(start_episode + 1, target_episodes + 1):
            rel_episode = episode - start_episode
            eps_episode = rel_episode if (resume is not None and is_finetune) else episode
            current_epsilon = compute_epsilon(eps_episode, eps_start, eps_end, eps_decay_episodes)
            obs, info = env.reset(seed=seed + episode)
            state_board = info["board"]
            done = False
            ep_reward = 0.0
            ep_steps = 0

            while not done:
                action = agent.select_action(
                    obs, info["action_mask"], epsilon=current_epsilon, rng=action_rng
                )
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = bool(terminated or truncated)
                next_board = next_info["board"]

                buffer.push(state_board, action, float(reward), next_board, done)
                total_steps += 1
                ep_steps += 1
                ep_reward += float(reward)

                if len(buffer) >= warmup_threshold:
                    if not warmup_completed:
                        warmup_completed = True
                        print(
                            f"[{resolved_run_name}] Replay buffer warm-up complete "
                            f"({len(buffer)} transitions at ep {episode}); starting gradient updates.",
                            flush=True,
                        )
                    if total_steps % train_every == 0:
                        batch = buffer.sample(
                            batch_size=batch_size,
                            rng=sample_rng,
                            augment=True,
                            mine_sample_ratio=mine_sample_ratio,
                        )
                        stats = agent.update(batch)
                        window_losses.append(stats["loss"])
                        window_mean_qs.append(stats["mean_q"])

                obs = next_obs
                info = next_info
                state_board = next_board

            last_episode = episode

            if lr_schedule == "cosine" and warmup_completed and scheduler.last_epoch < cosine_t_max:
                scheduler.step()

            if writer is not None and (
                episode % tb_ep_interval == 0 or episode == target_episodes
            ):
                current_lr_step = float(agent.optimizer.param_groups[0]["lr"])
                writer.add_scalar("train/epsilon", current_epsilon, episode)
                writer.add_scalar("train/lr", current_lr_step, episode)
                writer.add_scalar("train/episode_reward", ep_reward, episode)
                writer.add_scalar("train/episode_steps", ep_steps, episode)
                writer.add_scalar("train/buffer_size", len(buffer), episode)
                writer.add_scalar("train/mine_buffer_count", buffer.mine_count, episode)

            cadence_ep = rel_episode if (resume is not None and is_finetune) else episode
            should_eval = (eval_every > 0 and cadence_ep % eval_every == 0) or (
                episode == target_episodes
            )
            if should_eval:
                agent.online_net.eval()
                eval_metrics = evaluate_agent(
                    greedy_policy,
                    rows=rows,
                    cols=cols,
                    num_mines=num_mines,
                    num_games=eval_games,
                    seed=eval_seed,
                    include_mine_density=include_mine_density,
                )
                agent.online_net.train()
                last_eval_metrics = eval_metrics

                mean_loss = float(np.mean(window_losses)) if window_losses else 0.0
                mean_q = float(np.mean(window_mean_qs)) if window_mean_qs else 0.0
                window_losses.clear()
                window_mean_qs.clear()

                current_lr = float(agent.optimizer.param_groups[0]["lr"])
                elapsed_sec = elapsed_offset + (time.perf_counter() - start_time)
                eval_win_rate = float(eval_metrics["win_rate"])
                eval_safe_pct = float(eval_metrics["mean_safe_cleared_pct"])
                eval_frontier = float(eval_metrics["frontier_click_ratio"])

                if lr_schedule == "plateau" and warmup_completed:
                    if (not lr_gate_on_eps_floor) or (current_epsilon <= eps_end + 1e-9):
                        scheduler.step(eval_win_rate)

                if eval_win_rate > best_win_rate:
                    best_win_rate = eval_win_rate
                    use_ema_weights = agent.ema_net is not None
                    best_meta = _build_metadata(
                        episode,
                        total_steps,
                        current_epsilon,
                        current_lr,
                        best_win_rate,
                        elapsed_sec,
                        weights_source="ema" if use_ema_weights else "online",
                    )
                    agent.save_checkpoint(
                        best_ckpt_path,
                        metadata=best_meta,
                        use_ema_as_model=use_ema_weights,
                    )
                    agent.save_checkpoint(
                        run_best_ckpt_path,
                        metadata=best_meta,
                        use_ema_as_model=use_ema_weights,
                    )

                csv_writer.writerow(
                    [
                        episode,
                        total_steps,
                        f"{current_epsilon:.6f}",
                        f"{current_lr:.8g}",
                        f"{mean_loss:.6f}",
                        f"{mean_q:.6f}",
                        f"{eval_win_rate:.4f}",
                        f"{eval_safe_pct:.4f}",
                        f"{eval_frontier:.4f}",
                        f"{elapsed_sec:.2f}",
                    ]
                )
                csv_file.flush()

                if writer is not None:
                    writer.add_scalar("train/loss", mean_loss, episode)
                    writer.add_scalar("train/mean_q", mean_q, episode)
                    writer.add_scalar("train/epsilon", current_epsilon, episode)
                    writer.add_scalar("train/lr", current_lr, episode)
                    writer.add_scalar("eval/win_rate", eval_win_rate, episode)
                    writer.add_scalar("eval/safe_cleared_pct", eval_safe_pct, episode)
                    writer.add_scalar("eval/frontier_ratio", eval_frontier, episode)
                    writer.add_scalar(
                        "eval/steps_per_sec", float(eval_metrics["steps_per_sec"]), episode
                    )
                    writer.flush()

                print(
                    f"[{resolved_run_name}] Ep {episode}/{target_episodes} | "
                    f"Steps {total_steps} | Eps {current_epsilon:.3f} | LR {current_lr:.2e} | "
                    f"Loss {mean_loss:.4f} | MeanQ {mean_q:.3f} | "
                    f"Win {eval_win_rate:.2f}% | Safe {eval_safe_pct:.2f}% | "
                    f"Frontier {eval_frontier:.2f}% | {elapsed_sec:.1f}s",
                    flush=True,
                )

            if checkpoint_every > 0 and cadence_ep % checkpoint_every == 0:
                elapsed_sec = elapsed_offset + (time.perf_counter() - start_time)
                current_lr = float(agent.optimizer.param_groups[0]["lr"])
                ep_ckpt_path = checkpoint_dir / f"{resolved_run_name}_ep_{episode:06d}.pt"
                agent.save_checkpoint(
                    ep_ckpt_path,
                    metadata=_build_metadata(
                        episode,
                        total_steps,
                        current_epsilon,
                        current_lr,
                        best_win_rate,
                        elapsed_sec,
                    ),
                )
    except KeyboardInterrupt:
        print(f"\n[{resolved_run_name}] Interrupted at episode {last_episode}; saving latest checkpoint.")
    finally:
        elapsed_sec = elapsed_offset + (time.perf_counter() - start_time)
        current_lr = float(agent.optimizer.param_groups[0]["lr"])
        agent.save_checkpoint(
            latest_ckpt_path,
            metadata=_build_metadata(
                last_episode,
                total_steps,
                current_epsilon,
                current_lr,
                best_win_rate,
                elapsed_sec,
            ),
        )
        csv_file.close()
        if writer is not None:
            writer.close()

    return {
        "run_name": resolved_run_name,
        "device": str(agent.device),
        "last_episode": last_episode,
        "total_steps": total_steps,
        "update_steps": agent.update_steps,
        "warmup_completed": warmup_completed,
        "best_win_rate": best_win_rate,
        "latest_checkpoint": latest_ckpt_path,
        "best_checkpoint": best_ckpt_path if best_ckpt_path.is_file() else None,
        "run_best_checkpoint": run_best_ckpt_path if run_best_ckpt_path.is_file() else None,
        "csv_path": csv_path,
        "tb_dir": (tb_dir / resolved_run_name) if writer is not None else None,
        "last_eval": last_eval_metrics,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Headless Double DQN training loop for Minesweeper."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML training configuration (e.g. configs/board_6x6.yaml).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override target episodes (total episodes, or additional episodes with --finetune).",
    )
    parser.add_argument(
        "--extra-episodes",
        type=int,
        default=None,
        help="Run N additional episodes beyond a resumed checkpoint's episode.",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Weights-only .pt checkpoint path for cross-board warm-start.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Full .pt checkpoint path to resume or fine-tune from.",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Reset LR/scheduler/epsilon for fine-tuning when resuming a checkpoint.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Run identifier used for CSV logs, TensorBoard, and checkpoints.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override RNG seed from YAML.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override starting learning rate from YAML.",
    )
    parser.add_argument(
        "--lr-min",
        type=float,
        default=None,
        help="Override minimum learning rate from YAML.",
    )
    parser.add_argument(
        "--lr-schedule",
        default=None,
        choices=list(_VALID_LR_SCHEDULES),
        help="Override LR scheduler ('plateau' or 'cosine').",
    )
    parser.add_argument(
        "--eps-start",
        type=float,
        default=None,
        help="Override starting epsilon from YAML.",
    )
    parser.add_argument(
        "--eps-end",
        type=float,
        default=None,
        help="Override final epsilon floor from YAML.",
    )
    parser.add_argument(
        "--eps-decay-episodes",
        type=int,
        default=None,
        help="Override epsilon decay episode horizon from YAML.",
    )
    parser.add_argument(
        "--min-buffer-size",
        "--warmup-steps",
        dest="min_buffer_size",
        type=int,
        default=None,
        help="Override replay buffer warm-up transitions before gradient updates.",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=None,
        help="Override replay buffer capacity from YAML.",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help="Override EMA evaluation weight decay (e.g. 0.999, or 0 to disable).",
    )
    parser.add_argument(
        "--mine-sample-ratio",
        type=float,
        default=None,
        help="Override fraction of each batch sampled from terminal mine-hit transitions.",
    )
    parser.add_argument(
        "--train-every",
        type=int,
        default=None,
        help="Override environment-step gradient update cadence from YAML.",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable CUDA automatic mixed precision (AMP) during training.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=None,
        help="Override evaluation episode cadence from YAML.",
    )
    parser.add_argument(
        "--eval-games",
        type=int,
        default=None,
        help="Override number of fixed-seed evaluation games from YAML.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Override periodic checkpoint cadence from YAML.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Override checkpoint output directory from YAML.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Override CSV log output directory from YAML.",
    )
    parser.add_argument(
        "--tb-dir",
        default=None,
        help="Override TensorBoard output directory from YAML.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.init_from is not None and args.resume is not None:
        parser.error("--init-from and --resume are mutually exclusive.")
    if args.finetune and args.resume is None:
        parser.error("--finetune requires --resume <checkpoint_path>.")

    config = load_config(args.config)
    train_cfg = config["training"]
    if args.episodes is not None:
        train_cfg["episodes"] = int(args.episodes)
    if args.seed is not None:
        train_cfg["seed"] = int(args.seed)
    if args.lr is not None:
        train_cfg["lr"] = float(args.lr)
    if args.lr_min is not None:
        train_cfg["lr_min"] = float(args.lr_min)
    if args.lr_schedule is not None:
        train_cfg["lr_schedule"] = str(args.lr_schedule)
    if args.eps_start is not None:
        train_cfg["eps_start"] = float(args.eps_start)
    if args.eps_end is not None:
        train_cfg["eps_end"] = float(args.eps_end)
    if args.eps_decay_episodes is not None:
        train_cfg["eps_decay_episodes"] = int(args.eps_decay_episodes)
    if args.min_buffer_size is not None:
        train_cfg["min_buffer_size"] = int(args.min_buffer_size)
    if args.buffer_size is not None:
        train_cfg["buffer_size"] = int(args.buffer_size)
    if args.ema_decay is not None:
        train_cfg["ema_decay"] = float(args.ema_decay) if args.ema_decay > 0.0 else None
    if args.mine_sample_ratio is not None:
        train_cfg["mine_sample_ratio"] = float(args.mine_sample_ratio)
    if args.train_every is not None:
        train_cfg["train_every"] = int(args.train_every)
    if args.amp is not None:
        train_cfg["use_amp"] = bool(args.amp)
    if args.eval_every is not None:
        config["evaluation"]["eval_every"] = int(args.eval_every)
    if args.eval_games is not None:
        config["evaluation"]["eval_games"] = int(args.eval_games)
    if args.checkpoint_every is not None:
        config["checkpointing"]["checkpoint_every"] = int(args.checkpoint_every)
    if args.checkpoint_dir is not None:
        config["checkpointing"]["dir"] = str(args.checkpoint_dir)
    if args.log_dir is not None:
        config["logging"]["csv_dir"] = str(args.log_dir)
    if args.tb_dir is not None:
        config["logging"]["tensorboard_dir"] = str(args.tb_dir)

    override_lr = any(v is not None for v in (args.lr, args.lr_min, args.lr_schedule))
    return train(
        config,
        run_name=args.run_name,
        device=args.device,
        init_from=args.init_from,
        resume=args.resume,
        finetune=True if args.finetune else None,
        override_lr=override_lr,
        extra_episodes=args.extra_episodes,
    )


if __name__ == "__main__":
    main()
