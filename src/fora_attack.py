"""Feature-Oriented Reconstruction Attack (FORA) utilities."""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config import FORAConfig

try:  # Optional perceptual metric
    import lpips as lpips_lib
except Exception:  # pragma: no cover - optional dependency
    lpips_lib = None


@dataclass(slots=True)
class FORALogEntry:
    step: int
    total_loss: float
    adv_loss: float
    mkmmd_loss: float
    recon_loss: float


@dataclass(slots=True)
class FORAResult:
    reconstruction: torch.Tensor
    metrics: Dict[str, float]
    logs: List[FORALogEntry]


class FeatureDiscriminator(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        hidden = max(feature_dim // 2, 128)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InverseDecoder(nn.Module):
    def __init__(self, feature_dim: int, out_channels: int, image_size: int) -> None:
        super().__init__()
        self.image_size = image_size
        hidden = max(feature_dim // 2, 256)
        spatial = image_size // 8
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 256 * spatial * spatial),
            nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch = features.size(0)
        spatial = self.image_size // 8
        x = self.fc(features)
        x = x.view(batch, 256, spatial, spatial)
        return self.conv(x)


class GaussianKernel(nn.Module):
    def __init__(self, sigma: float) -> None:
        super().__init__()
        self.sigma = sigma

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        beta = 1.0 / (2 * self.sigma ** 2)
        dist = (x.unsqueeze(1) - y.unsqueeze(0)).pow(2).sum(dim=-1)
        return torch.exp(-beta * dist)


class MKMMDLoss(nn.Module):
    def __init__(self, sigmas: Sequence[float]) -> None:
        super().__init__()
        self.kernels = nn.ModuleList([GaussianKernel(s) for s in sigmas])

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for kernel in self.kernels:
            k_xx = kernel(x, x)
            k_yy = kernel(y, y)
            k_xy = kernel(x, y)
            loss = loss + (k_xx.mean() + k_yy.mean() - 2 * k_xy.mean())
        return loss


class FORAAttacker:
    """Simplified implementation of the FORA pipeline."""

    def __init__(
        self,
        substitute_builder: Callable[[], nn.Module],
        inverse_builder: Callable[[int], nn.Module],
        cfg: FORAConfig,
        device: torch.device,
        channel_stats: tuple[Sequence[float], Sequence[float]] = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.substitute_builder = substitute_builder
        self.inverse_builder = inverse_builder
        self.mean, self.std = channel_stats
        self.lpips_model = lpips_lib.LPIPS(net="alex").to(device).eval() if lpips_lib else None

    def reconstruct(
        self,
        target_features: torch.Tensor,
        reference_images: torch.Tensor,
        aux_loader: DataLoader,
    ) -> FORAResult:
        feature_dim = target_features.size(1)
        substitute = self.substitute_builder().to(self.device)
        decoder = self.inverse_builder(feature_dim).to(self.device)
        discriminator = FeatureDiscriminator(feature_dim).to(self.device)
        mkmmd = MKMMDLoss(sigmas=(2, 5, 10)).to(self.device)

        optim_sub = torch.optim.Adam(itertools.chain(substitute.parameters(), decoder.parameters()), lr=self.cfg.lr)
        optim_disc = torch.optim.Adam(discriminator.parameters(), lr=self.cfg.lr)
        target_dataset = TensorDataset(target_features)
        target_loader = DataLoader(target_dataset, batch_size=self.cfg.batch_size, shuffle=True, drop_last=True)
        if len(target_loader) == 0:
            raise RuntimeError("FORA requires at least one batch of smashed features.")
        target_iter = itertools.cycle(target_loader)
        aux_iter = itertools.cycle(aux_loader)

        logs: List[FORALogEntry] = []
        bce = nn.BCEWithLogitsLoss()
        for step in range(self.cfg.substitute_steps):
            target_batch = next(target_iter)[0].to(self.device)
            aux_images, _ = next(aux_iter)
            aux_images = aux_images.to(self.device)

            aux_features = substitute(aux_images)
            disc_real = discriminator(target_batch.detach())
            disc_fake = discriminator(aux_features.detach())
            real_labels = torch.ones_like(disc_real)
            fake_labels = torch.zeros_like(disc_fake)
            loss_disc = 0.5 * (bce(disc_real, real_labels) + bce(disc_fake, fake_labels))
            optim_disc.zero_grad(set_to_none=True)
            loss_disc.backward()
            optim_disc.step()

            adv_loss = bce(discriminator(aux_features), real_labels)
            mkmmd_loss = mkmmd(aux_features, target_batch)
            recon_images = decoder(aux_features)
            recon_loss = F.l1_loss(recon_images, aux_images)
            total_loss = (
                self.cfg.adv_weight * adv_loss
                + self.cfg.mkmmd_weight * mkmmd_loss
                + self.cfg.recon_weight * recon_loss
            )
            optim_sub.zero_grad(set_to_none=True)
            total_loss.backward()
            optim_sub.step()

            if step % self.cfg.log_every == 0 or step == self.cfg.substitute_steps - 1:
                logs.append(
                    FORALogEntry(
                        step=step,
                        total_loss=total_loss.detach().item(),
                        adv_loss=adv_loss.detach().item(),
                        mkmmd_loss=mkmmd_loss.detach().item(),
                        recon_loss=recon_loss.detach().item(),
                    )
                )

        with torch.no_grad():
            recon = decoder(target_features.to(self.device)).cpu()
            recon = torch.clamp(recon, -1.0, 1.0)

        metrics = self._compute_metrics(recon, reference_images)
        return FORAResult(reconstruction=recon, metrics=metrics, logs=logs)

    def _compute_metrics(self, generated: torch.Tensor, reference: torch.Tensor) -> Dict[str, float]:
        gen = self._denormalize(generated)
        ref = self._denormalize(reference)
        mse = F.mse_loss(gen, ref).item()
        psnr = -10 * torch.log10(torch.tensor(mse + 1e-8)).item()
        ssim_value = self._ssim(gen, ref)
        metrics = {"mse": mse, "psnr": psnr, "ssim": ssim_value}
        if self.lpips_model is not None:
            with torch.no_grad():
                lpips_score = self.lpips_model(gen * 2 - 1, ref * 2 - 1).mean().item()
            metrics["lpips"] = lpips_score
        return metrics

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.mean, device=x.device).view(1, -1, 1, 1)
        std = torch.tensor(self.std, device=x.device).view(1, -1, 1, 1)
        return torch.clamp(x * std + mean, 0.0, 1.0)

    def _ssim(self, img1: torch.Tensor, img2: torch.Tensor) -> float:
        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        mu_x = F.avg_pool2d(img1, 3, 1, 1)
        mu_y = F.avg_pool2d(img2, 3, 1, 1)
        sigma_x = F.avg_pool2d(img1 * img1, 3, 1, 1) - mu_x ** 2
        sigma_y = F.avg_pool2d(img2 * img2, 3, 1, 1) - mu_y ** 2
        sigma_xy = F.avg_pool2d(img1 * img2, 3, 1, 1) - mu_x * mu_y
        ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
        return ssim_map.mean().item()


__all__ = [
    "FORAAttacker",
    "FORAConfig",
    "FORAResult",
    "FORALogEntry",
    "InverseDecoder",
]
