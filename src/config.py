"""Configuration dataclasses for the split learning experiment."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence


@dataclass(slots=True)
class DatasetConfig:
    """Dataset-related hyperparameters."""

    name: str = "mnist"
    aux_name: str | None = None
    root: Path = field(default_factory=lambda: Path("./data"))
    download: bool = True
    num_workers: int = 2
    pin_memory: bool = True
    image_size: int | None = None
    channels: int | None = None
    celeba_split: str = "all"
    aux_split: str = "train"


@dataclass(slots=True)
class TrainingConfig:
    """Training hyperparameters for split learning."""

    epochs: int = 1
    batch_size: int = 8
    lr_client: float = 1e-3
    lr_server: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: Optional[float] = 1.0
    log_interval: int = 50
    max_grad_snapshots: int = 1
    architecture_mode: str = "static"  # static | random_pool | evolution
    pool_size: int = 3
    evolution_interval: int = 200
    evolution_max_depth: int = 5


@dataclass(slots=True)
class AttackConfig:
    """Hyperparameters for gradient-matching reconstruction."""

    steps: int = 300
    lr: float = 0.1
    tv_weight: float = 1e-4
    log_every: int = 20
    clamp_min: float = 0.0
    clamp_max: float = 1.0


@dataclass(slots=True)
class AUMConfig:
    """Architectural Uncertainty Mechanism parameters."""

    enabled: bool = False
    mode: str = "random_pool"  # random_pool | evolution
    pool_architectures: Sequence[str] | None = None
    switch_every: int = 1
    evolution_schedule: Sequence[int] | None = None
    max_width_scale: float = 2.0
    min_width_scale: float = 0.5


@dataclass(slots=True)
class FORAConfig:
    """Hyperparameters for the Feature-Oriented Reconstruction Attack."""

    substitute_steps: int = 2000
    inverse_steps: int = 2000
    batch_size: int = 64
    aux_batch_size: int = 64
    lr: float = 1e-3
    adv_weight: float = 1.0
    mkmmd_weight: float = 1.0
    recon_weight: float = 10.0
    content_weight: float = 1.0
    feature_dim: int = 512
    log_every: int = 100


@dataclass(slots=True)
class ExperimentConfig:
    """Top-level knobs for the experiment orchestration."""

    device: str = "cuda"
    snapshot_index: int = 0
    results_dir: Path = field(default_factory=lambda: Path("artifacts"))


__all__ = [
    "DatasetConfig",
    "TrainingConfig",
    "AttackConfig",
    "AUMConfig",
    "FORAConfig",
    "ExperimentConfig",
]
