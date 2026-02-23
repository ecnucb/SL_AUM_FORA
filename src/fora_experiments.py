"""Entry-point for FORA vs Architectural Uncertainty experiments."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch
from torchvision.utils import save_image

from .config import DatasetConfig, ExperimentConfig, FORAConfig, TrainingConfig
from .data import build_auxiliary_loader, build_dataloaders
from .fora_attack import FORAAttacker, FORAResult, InverseDecoder
from .models import build_client_by_name, build_server_tail
from .split_learning import SplitLearningSystem

_DATASET_STATS = {
    "cifar10": {"channels": 3, "image_size": 32, "num_classes": 10},
    "celeba": {"channels": 3, "image_size": 64, "num_classes": 2},
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Architectural Uncertainty vs FORA")
    parser.add_argument("--dataset", choices=list(_DATASET_STATS.keys()), default="cifar10")
    parser.add_argument("--aux-dataset", choices=["cifar10", "cinic10"], default="cinic10")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-snapshots", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--private-arch", type=str, default="residual")
    parser.add_argument("--public-arch", type=str, default="conv")
    parser.add_argument("--pool-archs", type=str, default="")
    parser.add_argument("--aum-mode", choices=["static", "random_pool", "evolution"], default="random_pool")
    parser.add_argument("--feature-dim", type=int, default=256)
    parser.add_argument("--results-dir", type=str, default="artifacts/fora_run")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically download torchvision datasets when missing (use --no-download to disable)",
    )
    parser.add_argument("--fora-steps", type=int, default=1500)
    parser.add_argument("--fora-lr", type=float, default=5e-4)
    parser.add_argument("--fora-log", type=int, default=100)
    parser.add_argument("--grad-snapshots", type=int, default=2)
    return parser


def _dataset_stats(name: str) -> Dict[str, int]:
    try:
        return _DATASET_STATS[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {name}") from exc


def _parse_pool_archs(pool_arg: str, private_arch: str) -> List[str]:
    arches = [a.strip() for a in pool_arg.split(",") if a.strip()]
    if not arches:
        arches = [private_arch]
    return arches


def _build_client_pool(arch_names: List[str], channels: int, image_size: int, feature_dim: int) -> List[torch.nn.Module]:
    return [
        build_client_by_name(name, in_channels=channels, image_size=image_size, feature_dim=feature_dim)
        for name in arch_names
    ]


def _save_image(tensor: torch.Tensor, path: Path, channels: int) -> None:
    vis = (torch.clamp(tensor, -1.0, 1.0) * 0.5) + 0.5
    if channels == 1:
        vis = vis.mean(dim=1, keepdim=True)
    save_image(vis, path)


def _run_fora(
    substitute_arch: str,
    cfg: FORAConfig,
    device: torch.device,
    channels: int,
    image_size: int,
    feature_dim: int,
    target_features: torch.Tensor,
    reference_images: torch.Tensor,
    aux_loader,
) -> FORAResult:
    stats = ([0.5] * channels, [0.5] * channels)
    attacker = FORAAttacker(
        substitute_builder=lambda: build_client_by_name(
            substitute_arch,
            in_channels=channels,
            image_size=image_size,
            feature_dim=feature_dim,
        ),
        inverse_builder=lambda feat_dim: InverseDecoder(feat_dim, channels, image_size),
        cfg=cfg,
        device=device,
        channel_stats=stats,
    )
    feature_matrix = target_features.view(target_features.size(0), -1)
    return attacker.reconstruct(feature_matrix, reference_images, aux_loader)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    stats = _dataset_stats(args.dataset)
    channels = stats["channels"]
    image_size = stats["image_size"]
    num_classes = stats["num_classes"]

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    dataset_cfg = DatasetConfig(
        name=args.dataset,
        aux_name=args.aux_dataset,
        root=Path(args.data_dir),
        download=args.download,
        num_workers=args.workers,
        pin_memory=True,
        image_size=image_size,
        channels=channels,
    )
    training_cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_grad_snapshots=args.max_snapshots,
        architecture_mode=args.aum_mode,
    )
    experiment_cfg = ExperimentConfig(device=args.device, results_dir=Path(args.results_dir))
    fora_cfg = FORAConfig(
        substitute_steps=args.fora_steps,
        inverse_steps=args.fora_steps,
        batch_size=args.batch_size,
        lr=args.fora_lr,
        log_every=args.fora_log,
        feature_dim=args.feature_dim,
    )

    train_loader, test_loader = build_dataloaders(dataset_cfg, training_cfg)
    aux_loader = build_auxiliary_loader(dataset_cfg, batch_size=args.batch_size)

    pool_archs = _parse_pool_archs(args.pool_archs, args.private_arch)
    client_pool = _build_client_pool(pool_archs, channels, image_size, args.feature_dim)
    server = build_server_tail(feature_dim=args.feature_dim, num_classes=num_classes)
    system = SplitLearningSystem(client_pool[0], server, device, client_pool=client_pool)

    snapshots = system.train(train_loader, training_cfg)
    accuracy = system.evaluate(test_loader)
    if not snapshots:
        raise RuntimeError("No snapshots captured. Increase --max-snapshots or training iterations.")
    snapshot = snapshots[-1]
    if snapshot.smashed is None:
        raise RuntimeError("Snapshot missing smashed activations. Ensure the training loop captured them.")

    target_features = snapshot.smashed
    reference_images = snapshot.images

    known_result = _run_fora(
        substitute_arch=args.private_arch,
        cfg=fora_cfg,
        device=device,
        channels=channels,
        image_size=image_size,
        feature_dim=args.feature_dim,
        target_features=target_features,
        reference_images=reference_images,
        aux_loader=aux_loader,
    )
    hidden_result = _run_fora(
        substitute_arch=args.public_arch,
        cfg=fora_cfg,
        device=device,
        channels=channels,
        image_size=image_size,
        feature_dim=args.feature_dim,
        target_features=target_features,
        reference_images=reference_images,
        aux_loader=aux_loader,
    )

    results_dir = experiment_cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    _save_image(reference_images, results_dir / "target.png", channels)
    _save_image(known_result.reconstruction, results_dir / "known_fora.png", channels)
    _save_image(hidden_result.reconstruction, results_dir / "hidden_fora.png", channels)

    summary = {
        "dataset": args.dataset,
        "aux_dataset": args.aux_dataset,
        "accuracy": accuracy,
        "aum_mode": args.aum_mode,
        "pool_archs": pool_archs,
        "known_metrics": known_result.metrics,
        "hidden_metrics": hidden_result.metrics,
        "known_logs": [asdict(entry) for entry in known_result.logs],
        "hidden_logs": [asdict(entry) for entry in hidden_result.logs],
    }
    with (results_dir / "fora_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
