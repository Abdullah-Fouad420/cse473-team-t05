"""Convolutional Variational Autoencoder (ConvVAE) for 64x64 RGB images.

Built from scratch with standard PyTorch layers, matching Team T05's ConvAutoencoder
backbone (channels=(32, 64, 128), k=4, s=2, p=1) for strict AE vs. VAE parity.

Parameter count with default channels (32, 64, 128):
    339,587 + 24,578 * latent_dim
    d=32  -> 1,126,083
    d=64  -> 1,912,579
    d=128 -> 3,485,571

Downstream classifier parity:
    VAEFeatureEncoder wraps encoder.features + encoder.fc_mu, yielding the exact
    same 1,215,818 trainable parameters at d=128 as ConvEncoder + LinearProbe.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from src.models.autoencoder import ConvDecoder, count_trainable_params


class ConvVAEEncoder(nn.Module):
    """Stride-2 conv stack followed by parallel Gaussian posterior heads (mu, logvar)."""

    def __init__(
        self,
        latent_dim: int = 64,
        channels: Tuple[int, ...] = (32, 64, 128),
        in_channels: int = 3,
        img_size: int = 64,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for c_out in channels:
            layers += [
                nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        side = img_size // (2 ** len(channels))
        if side * (2 ** len(channels)) != img_size:
            raise ValueError(f"img_size {img_size} is not divisible by 2**{len(channels)}")
        self.feature_shape = (c_in, side, side)
        self.latent_dim = latent_dim
        flat_dim = math.prod(self.feature_shape)
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x).flatten(1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(-10.0, 10.0)
        return mu, logvar


class VAEFeatureEncoder(nn.Module):
    """Deterministic feature extractor (x -> mu) with exact ConvEncoder param parity."""

    def __init__(self, vae_encoder: ConvVAEEncoder) -> None:
        super().__init__()
        self.features = vae_encoder.features
        self.fc_mu = vae_encoder.fc_mu
        self.latent_dim = vae_encoder.latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_mu(self.features(x).flatten(1))


class ConvVAE(nn.Module):
    """Convolutional Variational Autoencoder with reparameterization trick."""

    def __init__(
        self,
        latent_dim: int = 64,
        channels: Tuple[int, ...] = (32, 64, 128),
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ConvVAEEncoder(latent_dim=latent_dim, channels=channels)
        self.decoder = ConvDecoder(latent_dim=latent_dim, channels=channels)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor,
        logvar: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        if generator is not None:
            eps = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        else:
            eps = torch.randn_like(std)
        return mu + std * eps

    def encode_params(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    def encode(
        self,
        x: torch.Tensor,
        sample: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        mu, logvar = self.encoder(x)
        if sample:
            return self.reparameterize(mu, logvar, generator=generator)
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    @torch.no_grad()
    def sample_prior(
        self,
        n: int,
        device: str | torch.device,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn((n, self.latent_dim), generator=generator, device=device)
        imgs = self.decode(z)
        return z, imgs

    def forward(
        self,
        x: torch.Tensor,
        sample: Optional[bool] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        if sample is None:
            sample = self.training
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar, generator=generator) if sample else mu
        recon = self.decode(z)
        return {"recon": recon, "z": z, "mu": mu, "logvar": logvar}


def vae_elbo_loss(
    recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute beta-VAE ELBO loss: per-image SSE + beta * KL(q(z|x) || N(0, I))."""
    batch_size = x.size(0)
    recon_sse = F.mse_loss(recon, x, reduction="sum") / batch_size
    recon_mse = F.mse_loss(recon, x, reduction="mean")
    kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
    kl = kl_per_dim.sum(dim=1).mean()
    loss = recon_sse + beta * kl
    return {
        "loss": loss,
        "recon_sse": recon_sse,
        "recon_mse": recon_mse,
        "kl": kl,
        "kl_per_dim": kl_per_dim.mean(dim=0),
    }


def expected_vae_trainable_params(latent_dim: int) -> int:
    """Hand-derived parameter count for default channels (32, 64, 128)."""
    return 339_587 + 24_578 * latent_dim
