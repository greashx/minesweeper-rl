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
