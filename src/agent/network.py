"""Board-size-invariant Fully Convolutional Q-Network for Minesweeper."""

from __future__ import annotations

import torch
import torch.nn as nn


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

    @property
    def config(self) -> dict[str, int | str]:
        """Return architecture hyperparameters for checkpoint serialization."""
        return {
            "arch": "gn_resnet",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "num_layers": self.num_layers,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute flattened per-cell safety logits of shape ``(B, H * W)``."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got shape {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {x.shape[1]}"
            )
        features = self.blocks(self.stem(x))
        logits = self.head(features)
        return logits.flatten(start_dim=1)


def build_network(
    in_channels: int = 11,
    hidden_channels: int = 128,
    num_layers: int = 5,
    arch: str = "fcn",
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
        )
    raise ValueError(
        f"Unsupported network arch {arch!r}; expected 'fcn', 'resnet', or 'gn_resnet'"
    )
