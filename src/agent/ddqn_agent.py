"""Masked Double DQN agent and portable checkpoint serialization."""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.agent.network import build_network

INVALID_ACTION_VALUE: float = -1e9


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``'auto'`` to CUDA when available, otherwise CPU."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DDQNAgent:
    """Masked Double DQN agent wrapping ``MinesweeperFCN`` online and target networks."""

    def __init__(
        self,
        in_channels: int = 11,
        hidden_channels: int = 128,
        num_layers: int = 5,
        lr: float = 1e-3,
        gamma: float = 0.15,
        tau: float = 0.005,
        grad_clip: float = 1.0,
        hard_sync_every: int | None = None,
        ema_decay: float | None = None,
        use_amp: bool = False,
        arch: str = "fcn",
        dual_head: bool = False,
        safe_threshold: float = 0.99,
        win_alpha: float = 0.35,
        device: str | torch.device = "auto",
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if not (0.0 < tau <= 1.0):
            raise ValueError(f"tau must be in (0, 1], got {tau}")
        if grad_clip <= 0.0:
            raise ValueError(f"grad_clip must be > 0, got {grad_clip}")
        if hard_sync_every is not None and hard_sync_every < 1:
            raise ValueError(f"hard_sync_every must be >= 1 or None, got {hard_sync_every}")
        if ema_decay is not None and not (0.0 < ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1) or None, got {ema_decay}")

        self.device = resolve_device(device)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.grad_clip = float(grad_clip)
        self.hard_sync_every = int(hard_sync_every) if hard_sync_every is not None else None
        self.ema_decay = float(ema_decay) if ema_decay is not None else None
        self.arch = str(arch).lower()
        self.use_amp = bool(use_amp) and self.device.type == "cuda"
        if self.use_amp:
            self._amp_dtype: torch.dtype | None = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            self._grad_scaler: torch.amp.GradScaler | None = (
                torch.amp.GradScaler("cuda") if self._amp_dtype == torch.float16 else None
            )
        else:
            self._amp_dtype = None
            self._grad_scaler = None

        self.online_net = build_network(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            arch=self.arch,
            dual_head=dual_head,
            safe_threshold=safe_threshold,
            win_alpha=win_alpha,
        ).to(self.device)
        self.target_net = build_network(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            arch=self.arch,
            dual_head=dual_head,
            safe_threshold=safe_threshold,
            win_alpha=win_alpha,
        ).to(self.device)
        self.sync_target_hard()
        self.target_net.eval()
        for param in self.target_net.parameters():
            param.requires_grad_(False)

        self.ema_net: nn.Module | None = None
        if self.ema_decay is not None:
            self.ema_net = build_network(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                num_layers=num_layers,
                arch=self.arch,
                dual_head=dual_head,
                safe_threshold=safe_threshold,
                win_alpha=win_alpha,
            ).to(self.device)
            self.sync_ema_hard()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.update_steps = 0

    def _to_obs_batch(self, obs: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(obs, torch.Tensor):
            tensor = obs.to(device=self.device, dtype=torch.float32)
        else:
            arr = np.asarray(obs, dtype=np.float32)
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 4 or tensor.shape[0] != 1:
            raise ValueError(
                f"Expected observation of shape (C, H, W) or (1, C, H, W), got {tuple(tensor.shape)}"
            )
        return tensor

    def _predict_q_tensor(
        self,
        net: nn.Module,
        obs_t: torch.Tensor,
        *,
        tta: bool = False,
    ) -> torch.Tensor:
        """Compute flattened ``(H * W,)`` float32 Q-values, optionally averaging D4 symmetries."""
        if not tta:
            return net(obs_t).float().squeeze(0)

        _, _, rows, cols = obs_t.shape
        rotations = (0, 1, 2, 3) if rows == cols else (0, 2)
        symmetries = [(k, flip) for k in rotations for flip in (False, True)]

        base = obs_t.squeeze(0)  # (C, H, W)
        views: list[torch.Tensor] = []
        for k, flip in symmetries:
            v = torch.rot90(base, k=k, dims=(-2, -1)) if k != 0 else base
            if flip:
                v = torch.flip(v, dims=(-1,))
            views.append(v)

        batch_views = torch.stack(views, dim=0)  # (S, C, H, W)
        q_batch = net(batch_views).float().view(len(symmetries), rows, cols)
        if self.arch in ("gn_resnet", "ln_resnet"):
            # Safety-logit models ensemble cleanly in calibrated probability space.
            q_batch = torch.sigmoid(q_batch)

        inv_maps: list[torch.Tensor] = []
        for idx, (k, flip) in enumerate(symmetries):
            q_map = q_batch[idx]
            if flip:
                q_map = torch.flip(q_map, dims=(-1,))
            if k != 0:
                q_map = torch.rot90(q_map, k=(4 - k) % 4, dims=(-2, -1))
            inv_maps.append(q_map)

        return torch.stack(inv_maps, dim=0).mean(dim=0).reshape(-1)

    def predict_q_values(
        self,
        obs: np.ndarray | torch.Tensor,
        action_mask: np.ndarray | None = None,
        *,
        use_ema: bool = False,
        tta: bool = False,
    ) -> np.ndarray:
        """Return raw flattened Q-values ``(H * W,)`` on CPU under ``torch.no_grad()``."""
        obs_t = self._to_obs_batch(obs)
        expected_actions = obs_t.shape[2] * obs_t.shape[3]
        if action_mask is not None:
            mask_flat = np.asarray(action_mask, dtype=np.bool_).reshape(-1)
            if mask_flat.shape[0] != expected_actions:
                raise ValueError(
                    f"action_mask length {mask_flat.shape[0]} does not match H*W={expected_actions}"
                )

        net = self.ema_net if (use_ema and self.ema_net is not None) else self.online_net
        with torch.no_grad():
            q_values = self._predict_q_tensor(net, obs_t, tta=tta)
        return q_values.detach().cpu().numpy().astype(np.float32, copy=False)

    def select_action(
        self,
        obs: np.ndarray | torch.Tensor,
        action_mask: np.ndarray,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
        *,
        use_ema: bool = False,
        tta: bool = False,
    ) -> int:
        """Select a valid action using masked epsilon-greedy over ``online_net`` or ``ema_net``."""
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")

        mask_flat = np.asarray(action_mask, dtype=np.bool_).reshape(-1)
        valid_actions = np.flatnonzero(mask_flat)
        if valid_actions.size == 0:
            raise ValueError("action_mask contains no valid actions")

        generator = rng if rng is not None else np.random.default_rng()
        if epsilon > 0.0 and generator.random() < epsilon:
            return int(generator.choice(valid_actions))

        obs_t = self._to_obs_batch(obs)
        expected_actions = obs_t.shape[2] * obs_t.shape[3]
        if mask_flat.shape[0] != expected_actions:
            raise ValueError(
                f"action_mask length {mask_flat.shape[0]} does not match H*W={expected_actions}"
            )
        mask_t = torch.from_numpy(mask_flat).to(device=self.device, dtype=torch.bool)

        net = self.ema_net if (use_ema and self.ema_net is not None) else self.online_net
        with torch.no_grad():
            q_values = self._predict_q_tensor(net, obs_t, tta=tta).masked_fill(
                ~mask_t, INVALID_ACTION_VALUE
            )
            return int(q_values.argmax(dim=0).item())

    def _autocast_ctx(self) -> Any:
        if self.use_amp and self._amp_dtype is not None:
            return torch.amp.autocast(device_type="cuda", dtype=self._amp_dtype)
        return nullcontext()

    def compute_targets(
        self,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        next_masks: torch.Tensor,
        dones: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked Double DQN Bellman targets under ``torch.no_grad()``."""
        with torch.no_grad():
            with self._autocast_ctx():
                next_online_raw = self.online_net(next_obs)
                next_target_raw = self.target_net(next_obs)
            next_q_online = next_online_raw.float().masked_fill(
                ~next_masks, INVALID_ACTION_VALUE
            )
            best_next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_target = (
                next_target_raw.float().gather(1, best_next_actions).squeeze(1)
            )
            has_valid_next = next_masks.any(dim=1).to(dtype=torch.float32)
            not_done = (1.0 - dones) * has_valid_next
            return rewards + self.gamma * not_done * next_q_target

    def sync_target_soft(self) -> None:
        """Polyak-average ``online_net`` parameters into ``target_net``."""
        with torch.no_grad():
            for p_target, p_online in zip(
                self.target_net.parameters(), self.online_net.parameters(), strict=True
            ):
                p_target.data.mul_(1.0 - self.tau).add_(p_online.data, alpha=self.tau)

    def sync_target_hard(self) -> None:
        """Copy ``online_net`` weights identically into ``target_net``."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def sync_ema(self) -> None:
        """Update ``ema_net`` using exponential moving average of ``online_net``."""
        if self.ema_net is None or self.ema_decay is None:
            return
        one_minus_decay = 1.0 - self.ema_decay
        with torch.no_grad():
            for p_ema, p_online in zip(
                self.ema_net.parameters(), self.online_net.parameters(), strict=True
            ):
                p_ema.data.mul_(self.ema_decay).add_(p_online.data, alpha=one_minus_decay)

    def sync_ema_hard(self) -> None:
        """Copy ``online_net`` weights identically into frozen ``ema_net``."""
        if self.ema_net is None:
            return
        self.ema_net.load_state_dict(self.online_net.state_dict())
        self.ema_net.eval()
        for param in self.ema_net.parameters():
            param.requires_grad_(False)

    def _unpack_batch(
        self, batch: dict[str, Any] | tuple[Any, ...] | list[Any]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        if isinstance(batch, dict):
            obs = batch["obs"]
            actions = batch["actions"]
            rewards = batch["rewards"]
            next_obs = batch["next_obs"]
            next_masks = batch["next_masks"]
            dones = batch["dones"]
        elif isinstance(batch, (tuple, list)) and len(batch) == 6:
            obs, actions, rewards, next_obs, next_masks, dones = batch
        else:
            raise TypeError(
                "batch must be a dict with ReplayBuffer keys or a 6-tuple "
                "(obs, actions, rewards, next_obs, next_masks, dones)"
            )

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        next_masks_t = torch.as_tensor(next_masks, dtype=torch.bool, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        return obs_t, actions_t, rewards_t, next_obs_t, next_masks_t, dones_t

    def update(
        self, batch: dict[str, Any] | tuple[Any, ...] | list[Any]
    ) -> dict[str, float]:
        """Run one masked Double DQN gradient step and update the target network."""
        obs_t, actions_t, rewards_t, next_obs_t, next_masks_t, dones_t = self._unpack_batch(
            batch
        )

        self.online_net.train()
        with self._autocast_ctx():
            q_all = self.online_net(obs_t).float()
        q_selected = q_all.gather(1, actions_t.unsqueeze(1)).squeeze(1)
        targets = self.compute_targets(rewards_t, next_obs_t, next_masks_t, dones_t)

        loss = self.loss_fn(q_selected, targets)
        self.optimizer.zero_grad(set_to_none=True)
        if self._grad_scaler is not None:
            self._grad_scaler.scale(loss).backward()
            self._grad_scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=self.grad_clip)
            self._grad_scaler.step(self.optimizer)
            self._grad_scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=self.grad_clip)
            self.optimizer.step()
        self.sync_ema()

        self.update_steps += 1
        if self.hard_sync_every is not None:
            if self.update_steps % self.hard_sync_every == 0:
                self.sync_target_hard()
        else:
            self.sync_target_soft()

        with torch.no_grad():
            mean_q = float(q_selected.mean().item())
            max_q = float(q_selected.max().item())

        return {
            "loss": float(loss.item()),
            "mean_q": mean_q,
            "max_q": max_q,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        use_ema_as_model: bool = False,
    ) -> Path:
        """Atomically serialize model, target, optimizer, config, and metadata to ``.pt``."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f"{target_path.name}.tmp")

        use_ema = use_ema_as_model and self.ema_net is not None
        model_state = self.ema_net.state_dict() if use_ema else self.online_net.state_dict()
        target_state = self.ema_net.state_dict() if use_ema else self.target_net.state_dict()

        payload: dict[str, Any] = {
            "model_state_dict": model_state,
            "target_state_dict": target_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.online_net.config,
            "hyperparams": {
                "lr": self.lr,
                "gamma": self.gamma,
                "tau": self.tau,
                "grad_clip": self.grad_clip,
                "hard_sync_every": self.hard_sync_every,
                "ema_decay": self.ema_decay,
                "use_amp": self.use_amp,
            },
            "update_steps": self.update_steps,
            "metadata": dict(metadata) if metadata is not None else {},
        }
        if self.ema_net is not None:
            payload["ema_state_dict"] = self.ema_net.state_dict()
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
        return target_path

    def load_checkpoint(
        self,
        path: str | Path,
        weights_only: bool = False,
    ) -> dict[str, Any]:
        """Load a ``.pt`` checkpoint in weights-only (warm-start) or full resume mode."""
        ckpt_path = Path(path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        saved_config = checkpoint.get("config")
        if saved_config is not None:
            norm_saved = {**saved_config, "arch": str(saved_config.get("arch", "fcn")).lower()}
            norm_cur = {
                **self.online_net.config,
                "arch": str(self.online_net.config.get("arch", "fcn")).lower(),
            }
            if norm_saved != norm_cur:
                raise ValueError(
                    f"Checkpoint config {saved_config} does not match agent config "
                    f"{self.online_net.config}"
                )

        self.online_net.load_state_dict(checkpoint["model_state_dict"])
        if weights_only:
            self.target_net.load_state_dict(checkpoint["model_state_dict"])
        else:
            target_state = checkpoint.get("target_state_dict", checkpoint["model_state_dict"])
            self.target_net.load_state_dict(target_state)
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                for state in self.optimizer.state.values():
                    for key, value in state.items():
                        if isinstance(value, torch.Tensor):
                            state[key] = value.to(self.device)
            self.update_steps = int(checkpoint.get("update_steps", 0))

        self.target_net.eval()
        for param in self.target_net.parameters():
            param.requires_grad_(False)

        if self.ema_net is not None:
            if not weights_only and "ema_state_dict" in checkpoint:
                self.ema_net.load_state_dict(checkpoint["ema_state_dict"])
                self.ema_net.eval()
                for param in self.ema_net.parameters():
                    param.requires_grad_(False)
            else:
                self.sync_ema_hard()

        return dict(checkpoint.get("metadata", {}))
