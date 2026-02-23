"""Model definitions for the split learning study."""
from __future__ import annotations

from typing import Callable, Dict

import torch
from torch import nn


def _activation_factory(name: str) -> Callable[[], nn.Module]:
    name = name.lower()
    if name == "relu":
        return nn.ReLU
    if name == "gelu":
        return nn.GELU
    if name == "silu":
        return nn.SiLU
    raise ValueError(f"Unsupported activation: {name}")


class MLPClientHead(nn.Module):
    """Client-side feature extractor for split learning."""

    def __init__(
        self,
        in_channels: int = 1,
        image_size: int = 28,
        feature_dim: int = 128,
        activation: str = "relu",
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        act = _activation_factory(activation)
        flattened = image_size * image_size * in_channels
        layers = [
            nn.Flatten(),
            nn.Linear(flattened, 1024),
            act(),
            nn.Dropout(dropout_p),
            nn.Linear(1024, 512),
            act(),
            nn.Dropout(dropout_p),
            nn.Linear(512, feature_dim),
        ]
        self.feature_extractor = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)


class ConvClientHead(nn.Module):
    """Convolutional feature extractor used for color datasets."""

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        base_channels: int = 64,
        depth: int = 3,
        feature_dim: int = 256,
        activation: str = "relu",
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        act = _activation_factory(activation)
        layers: list[nn.Module] = []
        channels = in_channels
        for layer_idx in range(depth):
            out = base_channels * (2 ** layer_idx)
            stride = 2 if layer_idx < depth - 1 else 1
            layers.extend(
                [
                    nn.Conv2d(channels, out, kernel_size=3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(out),
                    act(),
                ]
            )
            if dropout_p > 0:
                layers.append(nn.Dropout2d(dropout_p))
            channels = out
        self.backbone = nn.Sequential(*layers)
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.projector(feats)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, activation: str = "relu") -> None:
        super().__init__()
        act = _activation_factory(activation)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            act(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ResidualClientHead(nn.Module):
    """Wide residual client head for hidden architectures."""

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        base_channels: int = 64,
        num_blocks: int = 4,
        feature_dim: int = 384,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            _activation_factory(activation)(),
        )
        blocks: list[nn.Module] = []
        channels = base_channels
        for _ in range(num_blocks):
            blocks.append(ResidualBlock(channels, activation=activation))
        self.blocks = nn.Sequential(*blocks)
        self.neck = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels * 2),
            _activation_factory(activation)(),
        )
        self.projector = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels * 2, feature_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.stem(x)
        feats = self.blocks(feats)
        feats = self.neck(feats)
        return self.projector(feats)


class ServerTail(nn.Module):
    """Server-side classifier head."""

    def __init__(self, feature_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        hidden = max(feature_dim // 2, 64)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class FullSplitModel(nn.Module):
    """Helper module that stitches client and server for attacks."""

    def __init__(self, client: nn.Module, server: nn.Module) -> None:
        super().__init__()
        self.client = client
        self.server = server

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        smashed = self.client(x)
        return self.server(smashed)


def build_private_client() -> MLPClientHead:
    return MLPClientHead(in_channels=1, image_size=28, feature_dim=128, activation="gelu", dropout_p=0.2)


def build_public_client() -> MLPClientHead:
    return MLPClientHead(in_channels=1, image_size=28, feature_dim=128, activation="relu", dropout_p=0.0)


def build_server_tail(feature_dim: int = 128, num_classes: int = 10) -> ServerTail:
    return ServerTail(feature_dim=feature_dim, num_classes=num_classes)


CLIENT_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "mlp": MLPClientHead,
    "conv": ConvClientHead,
    "residual": ResidualClientHead,
}


def build_client_by_name(name: str, **kwargs) -> nn.Module:
    try:
        builder = CLIENT_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown client architecture: {name}") from exc
    return builder(**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


__all__ = [
    "MLPClientHead",
    "ConvClientHead",
    "ResidualClientHead",
    "ServerTail",
    "FullSplitModel",
    "build_private_client",
    "build_public_client",
    "build_server_tail",
    "build_client_by_name",
    "count_parameters",
]
