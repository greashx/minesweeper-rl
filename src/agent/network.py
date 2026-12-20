"""Board-size-invariant Fully Convolutional Q-Network for Minesweeper."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def combine_safety_and_win_scores(
    safety_logits: torch.Tensor,
    win_logits: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    safe_threshold: float = 0.99,
    win_alpha: float = 0.35,
) -> torch.Tensor:
    """Combine calibrated safety logits with a gated forced-guess win-probability tie-breaker.

    When at least one valid cell has ``P(safe) >= safe_threshold``, returns ``safety_logits``
    unchanged to preserve deterministic logical deduction. During forced guesses
    (``max P(safe) < safe_threshold``), returns ``log P(safe) + win_alpha * log P(win)``,
    favoring information-gaining guesses that lead to board clears.
    """
    if win_alpha <= 0.0:
        return safety_logits

    s = safety_logits.float()
    w = win_logits.float()
    p_safe = torch.sigmoid(s)

    if valid_mask is not None:
        valid = valid_mask.to(device=s.device, dtype=torch.bool)
        max_p_safe = p_safe.masked_fill(~valid, -1.0).max(dim=1, keepdim=True).values
    else:
        max_p_safe = p_safe.max(dim=1, keepdim=True).values

    is_forced_guess = max_p_safe < float(safe_threshold)
    combined = F.logsigmoid(s) + float(win_alpha) * F.logsigmoid(w)
    out = torch.where(is_forced_guess, combined, s)
    return out.to(dtype=safety_logits.dtype)


class MinesweeperFCN(nn.Module):
    """Fully Convolutional Network mapping ``(B, C, H, W)`` boards to ``(B, H * W)`` Q-values.

    Uses only 3x3 padding-1 convolutions with ReLU activations followed by a 1x1 output head
    (no pooling and no BatchNorm) so the exact same weights generalize zero-shot across
    arbitrary board dimensions.
    """

    def __init__(
        self,
        in_channels: int = 11,
        hidden_channels: int = 128,
        num_layers: int = 5,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if hidden_channels < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_layers)

        layers: list[nn.Module] = []
        c_in = self.in_channels
        for _ in range(self.num_layers):
            layers.append(nn.Conv2d(c_in, self.hidden_channels, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            c_in = self.hidden_channels

        self.trunk = nn.Sequential(*layers)
        self.head = nn.Conv2d(self.hidden_channels, 1, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.trunk:
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.kaiming_normal_(self.head.weight, mode="fan_in", nonlinearity="linear")
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    @property
    def config(self) -> dict[str, int]:
        """Return architecture hyperparameters for checkpoint serialization."""
        return {
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "num_layers": self.num_layers,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute flattened per-cell Q-values of shape ``(B, H * W)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        features = self.trunk(x)
        q_map = self.head(features)
        return q_map.flatten(start_dim=1)


class ResidualBlock(nn.Module):
    """Board-size-invariant 3x3 residual convolution block (no BatchNorm, no pooling)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="relu")
        if self.conv1.bias is not None:
            nn.init.zeros_(self.conv1.bias)
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="relu")
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv1(x))
        out = self.conv2(out)
        return self.act(out + x)


class MinesweeperResNetFCN(nn.Module):
    """Deep Residual Fully Convolutional Q-Network for large Minesweeper boards (v2).

    Uses a 3x3 stem + ``num_blocks`` residual blocks (each 2x 3x3 convs) + 1x1 head
    with zero pooling and zero BatchNorm, expanding the receptive field (35x35 for 8 blocks)
    while remaining 100% board-size-invariant.
    """

    def __init__(
        self,
        in_channels: int = 12,
        hidden_channels: int = 128,
        num_blocks: int = 8,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if hidden_channels < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_blocks)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(self.hidden_channels) for _ in range(self.num_layers)]
        )
        self.head = nn.Conv2d(self.hidden_channels, 1, kernel_size=1)
        self._init_weights()

    def _init_weights(self) -> None:
        stem_conv = self.stem[0]
        if isinstance(stem_conv, nn.Conv2d):
            nn.init.kaiming_normal_(stem_conv.weight, mode="fan_in", nonlinearity="relu")
            if stem_conv.bias is not None:
                nn.init.zeros_(stem_conv.bias)
        nn.init.kaiming_normal_(self.head.weight, mode="fan_in", nonlinearity="linear")
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    @property
    def config(self) -> dict[str, int | str]:
        """Return architecture hyperparameters for checkpoint serialization."""
        return {
            "arch": "resnet",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "num_layers": self.num_layers,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute flattened per-cell Q-values of shape ``(B, H * W)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        features = self.blocks(self.stem(x))
        q_map = self.head(features)
        return q_map.flatten(start_dim=1)


class GNResidualBlock(nn.Module):
    """Board-size-invariant GroupNorm residual block with optional KataGo-style global context.

    Uses GroupNorm (works identically at batch size 1 on arbitrary HxW) and optional
    spatial mean-pooling broadcast so every cell can track board-wide deduced mine counts
    while preserving exact D4 dihedral symmetry equivariance.
    """

    def __init__(
        self,
        channels: int,
        num_groups: int = 8,
        *,
        use_global_context: bool = False,
    ) -> None:
        super().__init__()
        groups = min(num_groups, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1

        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU(inplace=True)

        self.use_global_context = bool(use_global_context)
        if self.use_global_context:
            bottleneck = max(8, channels // 4)
            self.g_fc1 = nn.Conv2d(channels, bottleneck, kernel_size=1)
            self.g_fc2 = nn.Conv2d(bottleneck, channels, kernel_size=1)
        else:
            self.g_fc1 = None
            self.g_fc2 = None

        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="relu")
        # Zero-init second GroupNorm scale so each residual block starts near identity.
        nn.init.zeros_(self.gn2.weight)
        nn.init.zeros_(self.gn2.bias)
        if self.g_fc1 is not None and self.g_fc2 is not None:
            nn.init.kaiming_normal_(self.g_fc1.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(self.g_fc1.bias)
            nn.init.zeros_(self.g_fc2.weight)
            nn.init.zeros_(self.g_fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.gn1(self.conv1(x)))
        if self.use_global_context and self.g_fc1 is not None and self.g_fc2 is not None:
            ctx = out.mean(dim=(-2, -1), keepdim=True)
            out = out + self.g_fc2(self.act(self.g_fc1(ctx)))
        out = self.gn2(self.conv2(out))
        return self.act(out + x)


class MinesweeperGNResNet(nn.Module):
    """v3 GroupNorm Residual FCN with global context pooling for arbitrary-size Minesweeper.

    Maps ``(B, 12, H, W)`` legal board observations to ``(B, H * W)`` per-cell safety logits
    (higher = safer, ``P(safe) = sigmoid(logit)``), 100% invariant to board size and
    equivariant under D4 symmetries.
    """

    def __init__(
        self,
        in_channels: int = 12,
        hidden_channels: int = 128,
        num_blocks: int = 6,
        *,
        dual_head: bool = False,
        safe_threshold: float = 0.99,
        win_alpha: float = 0.35,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if hidden_channels < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_blocks)
        self.dual_head = bool(dual_head)
        self.safe_threshold = float(safe_threshold)
        self.win_alpha = float(win_alpha)

        groups = min(8, self.hidden_channels)
        while groups > 1 and self.hidden_channels % groups != 0:
            groups -= 1

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, self.hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[
                GNResidualBlock(
                    self.hidden_channels,
                    num_groups=groups,
                    use_global_context=(idx % 2 == 1),
                )
                for idx in range(self.num_layers)
            ]
        )
        head_hidden = max(16, self.hidden_channels // 2)
        self.head = nn.Sequential(
            nn.Conv2d(self.hidden_channels, head_hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_hidden, 1, kernel_size=1),
        )
        self.win_head: nn.Sequential | None = None
        if self.dual_head:
            self.win_head = nn.Sequential(
                nn.Conv2d(self.hidden_channels, head_hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(head_hidden, 1, kernel_size=1),
            )
        self._init_weights()

    def _init_weights(self) -> None:
        stem_conv = self.stem[0]
        if isinstance(stem_conv, nn.Conv2d):
            nn.init.kaiming_normal_(stem_conv.weight, mode="fan_in", nonlinearity="relu")
        head_conv1 = self.head[0]
        head_conv2 = self.head[2]
        if isinstance(head_conv1, nn.Conv2d):
            nn.init.kaiming_normal_(head_conv1.weight, mode="fan_in", nonlinearity="relu")
            if head_conv1.bias is not None:
                nn.init.zeros_(head_conv1.bias)
        if isinstance(head_conv2, nn.Conv2d):
            nn.init.kaiming_normal_(head_conv2.weight, mode="fan_in", nonlinearity="linear")
            if head_conv2.bias is not None:
                nn.init.zeros_(head_conv2.bias)
        if self.win_head is not None:
            w_conv1 = self.win_head[0]
            w_conv2 = self.win_head[2]
            if isinstance(w_conv1, nn.Conv2d):
                nn.init.kaiming_normal_(w_conv1.weight, mode="fan_in", nonlinearity="relu")
                if w_conv1.bias is not None:
                    nn.init.zeros_(w_conv1.bias)
            if isinstance(w_conv2, nn.Conv2d):
                # Zero-init output layer so win_head starts neutral (P(win) = 0.5) everywhere.
                nn.init.zeros_(w_conv2.weight)
                if w_conv2.bias is not None:
                    nn.init.zeros_(w_conv2.bias)

    @property
    def config(self) -> dict[str, int | float | bool | str]:
        """Return architecture hyperparameters for checkpoint serialization."""
        cfg: dict[str, int | float | bool | str] = {
            "arch": "gn_resnet",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "num_layers": self.num_layers,
        }
        if self.dual_head:
            cfg["dual_head"] = True
            cfg["safe_threshold"] = self.safe_threshold
            cfg["win_alpha"] = self.win_alpha
        return cfg

    def forward_heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(safety_logits, win_logits)`` each of shape ``(B, H * W)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        features = self.blocks(self.stem(x))
        safety_logits = self.head(features).flatten(start_dim=1)
        win_logits = (
            self.win_head(features).flatten(start_dim=1)
            if self.win_head is not None
            else None
        )
        return safety_logits, win_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute flattened per-cell scores of shape ``(B, H * W)``."""
        safety_logits, win_logits = self.forward_heads(x)
        if win_logits is None:
            return safety_logits
        valid_mask = (x[:, 0] > 0.5).flatten(start_dim=1)
        return combine_safety_and_win_scores(
            safety_logits,
            win_logits,
            valid_mask=valid_mask,
            safe_threshold=self.safe_threshold,
            win_alpha=self.win_alpha,
        )


class LayerNorm2d(nn.Module):
    """Per-pixel channel LayerNorm over ``C`` only — zero spatial ``(H, W)`` dependence.

    Unlike ``GroupNorm``, this normalizes each ``(r, c)`` cell strictly across its own
    channels so active frontier activations are mathematically identical regardless of
    board dimensions or how large the unrevealed interior is.
    """

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) * torch.rsqrt(var + self.eps)
        return x_norm * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class LNResidualBlock(nn.Module):
    """Scale-invariant per-pixel LayerNorm residual block with frontier-masked global context.

    When ``use_global_context=True``, pools features strictly over the visible frontier
    mask (``frontier_mask``) so huge blank unrevealed interiors on large boards never
    dilute or shift the active region's feature statistics.
    """

    def __init__(
        self,
        channels: int,
        *,
        use_global_context: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.ln1 = LayerNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.ln2 = LayerNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        self.use_global_context = bool(use_global_context)
        if self.use_global_context:
            bottleneck = max(8, channels // 4)
            self.g_fc1 = nn.Conv2d(channels, bottleneck, kernel_size=1)
            self.g_fc2 = nn.Conv2d(bottleneck, channels, kernel_size=1)
        else:
            self.g_fc1 = None
            self.g_fc2 = None

        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.ln2.weight)
        nn.init.zeros_(self.ln2.bias)
        if self.g_fc1 is not None and self.g_fc2 is not None:
            nn.init.kaiming_normal_(self.g_fc1.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(self.g_fc1.bias)
            nn.init.zeros_(self.g_fc2.weight)
            nn.init.zeros_(self.g_fc2.bias)

    def forward(
        self,
        x: torch.Tensor,
        frontier_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.act(self.ln1(self.conv1(x)))
        if (
            self.use_global_context
            and self.g_fc1 is not None
            and self.g_fc2 is not None
            and frontier_mask is not None
        ):
            f_mask = frontier_mask.to(dtype=out.dtype)
            f_cnt = f_mask.sum(dim=(-2, -1), keepdim=True)
            has_frontier = (f_cnt > 0.5).to(dtype=out.dtype)
            f_ctx = (out * f_mask).sum(dim=(-2, -1), keepdim=True) / f_cnt.clamp_min(1.0)
            ctx_bias = self.g_fc2(self.act(self.g_fc1(f_ctx))) * has_frontier
            out = out + ctx_bias
        out = self.ln2(self.conv2(out))
        return self.act(out + x)


class MinesweeperLNResNet(nn.Module):
    """v3.1 Truly Scale-Invariant Residual FCN for arbitrary-size Minesweeper.

    Combines per-pixel ``LayerNorm2d`` (zero dependence on board area or hidden/revealed
    ratio) with frontier-masked global context pooling (computed strictly over the cells
    surrounding the current open area) so local clue patterns yield identical features on
    6x6, 16x30, 30x30, and 100x100 boards while still calibrating interior base-rate risk.
    """

    def __init__(
        self,
        in_channels: int = 12,
        hidden_channels: int = 128,
        num_blocks: int = 6,
        *,
        dual_head: bool = False,
        safe_threshold: float = 0.99,
        win_alpha: float = 0.35,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if hidden_channels < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        if num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")

        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_blocks)
        self.dual_head = bool(dual_head)
        self.safe_threshold = float(safe_threshold)
        self.win_alpha = float(win_alpha)

        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1, bias=False),
            LayerNorm2d(self.hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [
                LNResidualBlock(
                    self.hidden_channels,
                    use_global_context=(idx % 2 == 1),
                )
                for idx in range(self.num_layers)
            ]
        )
        head_hidden = max(16, self.hidden_channels // 2)
        self.head = nn.Sequential(
            nn.Conv2d(self.hidden_channels, head_hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_hidden, 1, kernel_size=1),
        )
        self.win_head: nn.Sequential | None = None
        if self.dual_head:
            self.win_head = nn.Sequential(
                nn.Conv2d(self.hidden_channels, head_hidden, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(head_hidden, 1, kernel_size=1),
            )
        self._init_weights()

    def _init_weights(self) -> None:
        stem_conv = self.stem[0]
        if isinstance(stem_conv, nn.Conv2d):
            nn.init.kaiming_normal_(stem_conv.weight, mode="fan_in", nonlinearity="relu")
        head_conv1 = self.head[0]
        head_conv2 = self.head[2]
        if isinstance(head_conv1, nn.Conv2d):
            nn.init.kaiming_normal_(head_conv1.weight, mode="fan_in", nonlinearity="relu")
            if head_conv1.bias is not None:
                nn.init.zeros_(head_conv1.bias)
        if isinstance(head_conv2, nn.Conv2d):
            nn.init.kaiming_normal_(head_conv2.weight, mode="fan_in", nonlinearity="linear")
            if head_conv2.bias is not None:
                nn.init.zeros_(head_conv2.bias)
        if self.win_head is not None:
            w_conv1 = self.win_head[0]
            w_conv2 = self.win_head[2]
            if isinstance(w_conv1, nn.Conv2d):
                nn.init.kaiming_normal_(w_conv1.weight, mode="fan_in", nonlinearity="relu")
                if w_conv1.bias is not None:
                    nn.init.zeros_(w_conv1.bias)
            if isinstance(w_conv2, nn.Conv2d):
                nn.init.zeros_(w_conv2.weight)
                if w_conv2.bias is not None:
                    nn.init.zeros_(w_conv2.bias)

    @property
    def config(self) -> dict[str, int | float | bool | str]:
        """Return architecture hyperparameters for checkpoint serialization."""
        cfg: dict[str, int | float | bool | str] = {
            "arch": "ln_resnet",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "num_layers": self.num_layers,
        }
        if self.dual_head:
            cfg["dual_head"] = True
            cfg["safe_threshold"] = self.safe_threshold
            cfg["win_alpha"] = self.win_alpha
        return cfg

    def forward_heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return ``(safety_logits, win_logits)`` each of shape ``(B, H * W)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        # Channel 10 is the visible frontier mask (hidden cells surrounding the open area).
        frontier_mask = x[:, 10:11] if self.in_channels >= 11 else None
        h = self.stem(x)
        for block in self.blocks:
            h = block(h, frontier_mask=frontier_mask)
        safety_logits = self.head(h).flatten(start_dim=1)
        win_logits = (
            self.win_head(h).flatten(start_dim=1)
            if self.win_head is not None
            else None
        )
        return safety_logits, win_logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute flattened per-cell scores of shape ``(B, H * W)``."""
        safety_logits, win_logits = self.forward_heads(x)
        if win_logits is None:
            return safety_logits
        valid_mask = (x[:, 0] > 0.5).flatten(start_dim=1)
        return combine_safety_and_win_scores(
            safety_logits,
            win_logits,
            valid_mask=valid_mask,
            safe_threshold=self.safe_threshold,
            win_alpha=self.win_alpha,
        )


def build_network(
    in_channels: int = 11,
    hidden_channels: int = 128,
    num_layers: int = 5,
    arch: str = "fcn",
    *,
    dual_head: bool = False,
    safe_threshold: float = 0.99,
    win_alpha: float = 0.35,
) -> nn.Module:
    """Instantiate a board-size-invariant Minesweeper network by architecture name."""
    arch_norm = str(arch).lower()
    if arch_norm == "fcn":
        return MinesweeperFCN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
        )
    if arch_norm == "resnet":
        return MinesweeperResNetFCN(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_layers,
        )
    if arch_norm == "gn_resnet":
        return MinesweeperGNResNet(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_layers,
            dual_head=dual_head,
            safe_threshold=safe_threshold,
            win_alpha=win_alpha,
        )
    if arch_norm == "ln_resnet":
        return MinesweeperLNResNet(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_layers,
            dual_head=dual_head,
            safe_threshold=safe_threshold,
            win_alpha=win_alpha,
        )
    raise ValueError(
        f"Unsupported network arch {arch!r}; expected 'fcn', 'resnet', 'gn_resnet', or 'ln_resnet'"
    )
