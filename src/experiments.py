"""Experiment entry-point for the split learning privacy study."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import torch
from torch.nn import functional as F
from torchvision.utils import save_image

from .attack import GradientMatchingAttacker, ReconstructionResult
from .config import AttackConfig, DatasetConfig, ExperimentConfig, TrainingConfig
from .data import build_dataloaders
from .models import (
    FullSplitModel,
    build_private_client,
    build_public_client,
    build_server_tail,
)
from .split_learning import GradientSnapshot, SplitLearningSystem


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split learning privacy experiment")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr-client", type=float, default=1e-3)
    parser.add_argument("--lr-server", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--attack-steps", type=int, default=400)
    parser.add_argument("--attack-lr", type=float, default=0.15)
    parser.add_argument("--tv-weight", type=float, default=1e-4)
    parser.add_argument("--attack-log", type=int, default=20)
    parser.add_argument("--results-dir", type=str, default="artifacts")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--snapshot-index", type=int, default=0)
    parser.add_argument("--max-snapshots", type=int, default=1)
    return parser


def _select_device(preferred: str) -> torch.device:
    if preferred == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device(preferred)
    return torch.device("cpu")


def _make_full_model(client_factory, server_factory) -> FullSplitModel:
    return FullSplitModel(client=client_factory(), server=server_factory())


def _compute_metrics(reconstruction: torch.Tensor, reference: torch.Tensor) -> Dict[str, float]:
    mse = F.mse_loss(reconstruction, reference).item()
    psnr = 20 * math.log10(1.0) - 10 * math.log10(mse + 1e-8)
    l2 = torch.norm(reconstruction - reference).item() / reference.size(0)
    return {"mse": mse, "psnr": psnr, "l2": l2}


def _save_image_grid(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(tensor, path)


def _serialize_logs(result: ReconstructionResult) -> List[Dict[str, float]]:
    return [
        {
            "step": entry.step,
            "objective": entry.objective,
            "grad_loss": entry.grad_loss,
            "tv_loss": entry.tv_loss,
        }
        for entry in result.logs
    ]


def run() -> None:
    args = _build_parser().parse_args()

    dataset_cfg = DatasetConfig(root=Path(args.data_dir))
    training_cfg = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_client=args.lr_client,
        lr_server=args.lr_server,
        grad_clip=args.grad_clip,
        max_grad_snapshots=args.max_snapshots,
    )
    attack_cfg = AttackConfig(
        steps=args.attack_steps,
        lr=args.attack_lr,
        tv_weight=args.tv_weight,
        log_every=args.attack_log,
    )
    experiment_cfg = ExperimentConfig(
        device=args.device,
        results_dir=Path(args.results_dir),
        snapshot_index=args.snapshot_index,
    )

    device = _select_device(experiment_cfg.device)
    train_loader, test_loader = build_dataloaders(dataset_cfg, training_cfg)

    client_model = build_private_client()
    server_model = build_server_tail()
    system = SplitLearningSystem(client_model, server_model, device)

    snapshots = system.train(train_loader, training_cfg)
    accuracy = system.evaluate(test_loader)

    if not snapshots:
        raise RuntimeError("No gradient snapshots captured. Increase max_snapshots or training steps.")
    snapshot_idx = min(experiment_cfg.snapshot_index, len(snapshots) - 1)
    snapshot = snapshots[snapshot_idx]

    state_dict = snapshot.state_dict

    known_attacker = GradientMatchingAttacker(
        model_builder=lambda: _make_full_model(build_private_client, build_server_tail),
        attack_cfg=attack_cfg,
        device=device,
    )
    hidden_attacker = GradientMatchingAttacker(
        model_builder=lambda: _make_full_model(build_public_client, build_server_tail),
        attack_cfg=attack_cfg,
        device=device,
    )

    known_result = known_attacker.reconstruct(snapshot.gradients, snapshot.labels, state_dict)
    hidden_result = hidden_attacker.reconstruct(snapshot.gradients, snapshot.labels, state_dict)

    reference = snapshot.images
    known_metrics = _compute_metrics(known_result.reconstruction.cpu(), reference)
    hidden_metrics = _compute_metrics(hidden_result.reconstruction.cpu(), reference)

    results_dir = experiment_cfg.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    _save_image_grid(reference, results_dir / "original.png")
    _save_image_grid(known_result.reconstruction, results_dir / "known_reconstruction.png")
    _save_image_grid(hidden_result.reconstruction, results_dir / "hidden_reconstruction.png")

    summary = {
        "test_accuracy": accuracy,
        "snapshot_batch": snapshot.batch_index,
        "known_metrics": known_metrics,
        "hidden_metrics": hidden_metrics,
        "known_logs": _serialize_logs(known_result),
        "hidden_logs": _serialize_logs(hidden_result),
    }

    with (results_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
