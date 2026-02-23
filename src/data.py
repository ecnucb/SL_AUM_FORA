"""Dataset utilities for split learning experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .config import DatasetConfig, TrainingConfig


_DATASET_IMAGE_SIZES = {
    "mnist": 28,
    "cifar10": 32,
    "celeba": 64,
    "cinic10": 32,
}

_DATASET_CHANNELS = {
    "mnist": 1,
    "cifar10": 3,
    "celeba": 3,
    "cinic10": 3,
}


class CelebASmileDataset(datasets.CelebA):
    """Thin wrapper that exposes a binary smiling attribute label."""

    target_attr = "Smiling"

    def __getitem__(self, index):  # type: ignore[override]
        image, attrs = super().__getitem__(index)
        attr_idx = self.attr_names.index(self.target_attr)
        label = int(attrs[attr_idx] > 0)
        return image, label


def _infer_image_size(cfg: DatasetConfig) -> int:
    if cfg.image_size is not None:
        return cfg.image_size
    return _DATASET_IMAGE_SIZES.get(cfg.name.lower(), 32)


def _infer_channels(cfg: DatasetConfig) -> int:
    if cfg.channels is not None:
        return cfg.channels
    return _DATASET_CHANNELS.get(cfg.name.lower(), 3)


def _build_transforms(cfg: DatasetConfig, train: bool) -> transforms.Compose:
    size = _infer_image_size(cfg)
    channels = _infer_channels(cfg)
    augment: list = []
    if train and cfg.name.lower() != "mnist":
        augment.append(transforms.RandomHorizontalFlip())
    if size != 28 or cfg.name.lower() != "mnist":
        augment.append(transforms.Resize(size))
    augment.append(transforms.ToTensor())
    if channels == 1:
        augment.insert(0, transforms.Grayscale(num_output_channels=1))
    mean = 0.5 if channels == 1 else 0.5
    std = 0.5 if channels == 1 else 0.5
    augment.append(transforms.Normalize(mean=[mean] * channels, std=[std] * channels))
    return transforms.Compose(augment)


def _build_dataset(name: str, cfg: DatasetConfig, train: bool, transform) -> Dataset:
    name = name.lower()
    root = str(Path(cfg.root))
    if name == "mnist":
        return datasets.MNIST(root=root, train=train, download=cfg.download, transform=transform)
    if name == "cifar10":
        return datasets.CIFAR10(root=root, train=train, download=cfg.download, transform=transform)
    if name == "celeba":
        split = "train" if train else "valid"
        return CelebASmileDataset(root=root, split=split, download=cfg.download, transform=transform)
    if name == "cinic10":
        subset = "train" if train else "valid"
        folder = Path(root) / "cinic10" / subset
        if not folder.exists():
            raise FileNotFoundError(
                f"Expected CINIC-10 data under {folder}. Please place the extracted ImageFolder structure there."
            )
        return datasets.ImageFolder(str(folder), transform=transform)
    raise ValueError(f"Unsupported dataset: {name}")


def build_dataloaders(
    dataset_cfg: DatasetConfig,
    training_cfg: TrainingConfig,
) -> Tuple[DataLoader, DataLoader]:
    """Return train and test dataloaders for the configured dataset."""

    transform_train = _build_transforms(dataset_cfg, train=True)
    transform_test = _build_transforms(dataset_cfg, train=False)

    train_set = _build_dataset(dataset_cfg.name, dataset_cfg, train=True, transform=transform_train)
    test_set = _build_dataset(dataset_cfg.name, dataset_cfg, train=False, transform=transform_test)

    loader_kwargs = dict(
        num_workers=dataset_cfg.num_workers,
        pin_memory=dataset_cfg.pin_memory and torch.cuda.is_available(),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=training_cfg.batch_size,
        shuffle=True,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=training_cfg.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    return train_loader, test_loader


def build_auxiliary_loader(dataset_cfg: DatasetConfig, batch_size: int) -> DataLoader:
    """Return a dataloader for the auxiliary public dataset used by FORA."""

    if not dataset_cfg.aux_name:
        raise ValueError("DatasetConfig.aux_name must be specified for FORA experiments.")

    aux_cfg = DatasetConfig(
        name=dataset_cfg.aux_name,
        root=dataset_cfg.root,
        download=dataset_cfg.download,
        num_workers=dataset_cfg.num_workers,
        pin_memory=dataset_cfg.pin_memory,
        image_size=dataset_cfg.image_size,
        channels=dataset_cfg.channels,
        aux_split=dataset_cfg.aux_split,
    )

    transform = _build_transforms(aux_cfg, train=True)
    aux_dataset = _build_dataset(dataset_cfg.aux_name, aux_cfg, train=True, transform=transform)
    loader = DataLoader(
        aux_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=aux_cfg.num_workers,
        pin_memory=aux_cfg.pin_memory and torch.cuda.is_available(),
        drop_last=True,
    )
    return loader


__all__ = ["build_dataloaders", "build_auxiliary_loader", "CelebASmileDataset"]
