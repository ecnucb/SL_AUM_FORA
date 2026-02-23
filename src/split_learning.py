"""Split learning training utilities."""
from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import chain
from typing import Dict, Iterable, List, Sequence

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from .config import TrainingConfig


@dataclass(slots=True)
class GradientSnapshot:
    """Container for everything needed by the attacker."""

    gradients: List[torch.Tensor]
    images: torch.Tensor
    labels: torch.Tensor
    state_dict: Dict[str, torch.Tensor]
    batch_index: int
    smashed: torch.Tensor | None = None
    architecture_id: int | None = None


class SplitLearningSystem:
    """Encapsulates the client/server models and training loop."""

    def __init__(
        self,
        client: nn.Module,
        server: nn.Module,
        device: torch.device,
        *,
        client_pool: Sequence[nn.Module] | None = None,
    ) -> None:
        if client_pool is None:
            self.clients = nn.ModuleList([client.to(device)])
        else:
            self.clients = nn.ModuleList([c.to(device) for c in client_pool])
        self.client = self.clients[0]
        self.server = server.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self._active_index = 0

    def train(
        self,
        train_loader: Iterable,
        cfg: TrainingConfig,
    ) -> List[GradientSnapshot]:
        client_opts = [
            torch.optim.Adam(c.parameters(), lr=cfg.lr_client, weight_decay=cfg.weight_decay)
            for c in self.clients
        ]
        server_opt = torch.optim.Adam(self.server.parameters(), lr=cfg.lr_server, weight_decay=cfg.weight_decay)

        snapshots: List[GradientSnapshot] = []
        global_step = 0

        for epoch in range(cfg.epochs):
            for client in self.clients:
                client.train()
            self.server.train()
            for batch_idx, (images, labels) in enumerate(train_loader):
                images = images.to(self.device)
                labels = labels.to(self.device)

                client, idx = self._select_client(cfg, global_step)
                client_opt = client_opts[idx]
                client_opt.zero_grad(set_to_none=True)
                server_opt.zero_grad(set_to_none=True)

                smashed = client(images)
                logits = self.server(smashed)
                loss = self.criterion(logits, labels)
                loss.backward()

                if cfg.grad_clip is not None:
                    clip_grad_norm_(client.parameters(), cfg.grad_clip)
                    clip_grad_norm_(self.server.parameters(), cfg.grad_clip)

                client_opt.step()
                server_opt.step()

                if cfg.max_grad_snapshots > 0:
                    snapshot = self._snapshot(images, labels, batch_idx, smashed=smashed, architecture_id=idx)
                    if len(snapshots) >= cfg.max_grad_snapshots:
                        snapshots.pop(0)
                    snapshots.append(snapshot)

                global_step += 1

        return snapshots

    def evaluate(self, loader: Iterable, architecture_index: int = 0) -> float:
        idx = max(0, min(architecture_index, len(self.clients) - 1))
        self.clients[idx].eval()
        self.server.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                logits = self.server(self.clients[idx](images))
                predictions = torch.argmax(logits, dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        return correct / max(total, 1)

    def _snapshot(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        batch_idx: int,
        *,
        smashed: torch.Tensor | None = None,
        architecture_id: int | None = None,
    ) -> GradientSnapshot:
        client_index = architecture_id if architecture_id is not None else 0
        client = self.clients[client_index]
        grads = [
            p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            for p in chain(client.parameters(), self.server.parameters())
        ]
        state = {
            f"client.{k}": v.detach().cpu().clone() for k, v in client.state_dict().items()
        }
        state.update({f"server.{k}": v.detach().cpu().clone() for k, v in self.server.state_dict().items()})
        return GradientSnapshot(
            gradients=[g.cpu() for g in grads],
            images=images.detach().cpu().clone(),
            labels=labels.detach().cpu().clone(),
            state_dict=state,
            batch_index=batch_idx,
            smashed=smashed.detach().cpu().clone() if smashed is not None else None,
            architecture_id=architecture_id,
        )

    def _select_client(self, cfg: TrainingConfig, step: int) -> tuple[nn.Module, int]:
        if len(self.clients) == 1 or cfg.architecture_mode == "static":
            return self.clients[0], 0
        if cfg.architecture_mode == "random_pool":
            if step % max(cfg.pool_size, 1) == 0:
                self._active_index = random.randrange(len(self.clients))
            return self.clients[self._active_index], self._active_index
        if cfg.architecture_mode == "evolution":
            stage = min(step // max(cfg.evolution_interval, 1), len(self.clients) - 1)
            self._active_index = stage
            return self.clients[stage], stage
        return self.clients[0], 0


__all__ = ["SplitLearningSystem", "GradientSnapshot"]
