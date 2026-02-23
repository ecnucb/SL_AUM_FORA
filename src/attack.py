"""Gradient matching attacker implementation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .config import AttackConfig


@dataclass(slots=True)
class ReconstructionLog:
    step: int
    objective: float
    grad_loss: float
    tv_loss: float


@dataclass(slots=True)
class ReconstructionResult:
    reconstruction: torch.Tensor
    logs: List[ReconstructionLog]


def _concat_gradients(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.view(-1) for g in grads])


def total_variation(x: torch.Tensor) -> torch.Tensor:
    """Isotropic TV regularizer."""
    diff_h = x[:, :, 1:, :] - x[:, :, :-1, :]
    diff_w = x[:, :, :, 1:] - x[:, :, :, :-1]
    return (diff_h.abs().mean() + diff_w.abs().mean())


class GradientMatchingAttacker:
    """Implements a simplified DLG-style gradient matching attack."""

    def __init__(
        self,
        model_builder: Callable[[], nn.Module],
        attack_cfg: AttackConfig,
        device: torch.device,
    ) -> None:
        self.model_builder = model_builder
        self.cfg = attack_cfg
        self.device = device

    def reconstruct(
        self,
        target_grads: Sequence[torch.Tensor],
        labels: torch.Tensor,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> ReconstructionResult:
        model = self.model_builder().to(self.device)
        if state_dict is not None:
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    "State dict mismatch: "
                    f"missing={missing}, unexpected={unexpected}"
                )
        for parameter in model.parameters():
            parameter.requires_grad_(True)

        dummy_data = torch.randn(
            labels.size(0),
            1,
            28,
            28,
            device=self.device,
            requires_grad=True,
        )

        observed_grads = [g.to(self.device) for g in target_grads]
        optimizer = torch.optim.Adam([dummy_data], lr=self.cfg.lr)
        logs: List[ReconstructionLog] = []

        for step in range(self.cfg.steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model(dummy_data)
            loss = F.cross_entropy(logits, labels.to(self.device))
            current_grads = torch.autograd.grad(
                loss,
                model.parameters(),
                create_graph=True,
            )
            grad_loss = 0.0
            for obs, cur in zip(observed_grads, current_grads):
                grad_loss = grad_loss + F.mse_loss(cur, obs)
            tv = total_variation(dummy_data) * self.cfg.tv_weight
            objective = grad_loss + tv
            objective.backward()
            optimizer.step()
            with torch.no_grad():
                dummy_data.clamp_(self.cfg.clamp_min, self.cfg.clamp_max)

            if step % self.cfg.log_every == 0 or step == self.cfg.steps - 1:
                logs.append(
                    ReconstructionLog(
                        step=step,
                        objective=objective.detach().item(),
                        grad_loss=grad_loss.detach().item(),
                        tv_loss=tv.detach().item(),
                    )
                )

        return ReconstructionResult(
            reconstruction=dummy_data.detach().cpu(),
            logs=logs,
        )


__all__ = [
    "GradientMatchingAttacker",
    "ReconstructionResult",
    "ReconstructionLog",
    "total_variation",
]
