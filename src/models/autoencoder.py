"""Convolutional autoencoder for 64x64 RGB images (CSE473 Milestone 1, Step 2).

Built from scratch with standard PyTorch layers only (no pretrained weights,
no ready-made autoencoder classes).

Shapes (default channels=(32, 64, 128), latent_dim=d):
    Encoder: (B,3,64,64) -> (B,32,32,32) -> (B,64,16,16) -> (B,128,8,8) -> flatten 8192 -> (B,d)
    Decoder: (B,d) -> 8192 -> (B,128,8,8) -> (B,64,16,16) -> (B,32,32,32) -> (B,3,64,64) in [0,1]

Trainable parameters with the default channels: 339,587 + 16,385 * d
    d=32 -> 863,907    d=64 -> 1,388,227    d=128 -> 2,436,867

Interface used by teammates (latent analysis, probes, fine-tuning):
    enc = ConvEncoder(latent_dim);  z = enc(x)        # x: float (B,3,64,64) in [0,1]; z: (B,d), no activation
    dec = ConvDecoder(latent_dim);  x_hat = dec(z)    # x_hat: (B,3,64,64) in [0,1]
    ae = ConvAutoencoder(latent_dim); ae.encode(x) -> z, ae.decode(z) -> x_hat,
    ae(x) -> {"recon": x_hat, "z": z}           # team interface contract (configs stub from Day 1)
Always call .eval() before extracting latents: BatchNorm must use its running statistics.
"""
from __future__ import annotations

import math
from typing import Dict

import torch
from torch import nn


class ConvEncoder(nn.Module):
    """Stride-2 conv stack (k=4, s=2, p=1 halves H and W) followed by a linear bottleneck."""

    def __init__(self, latent_dim: int = 64, channels: tuple[int, ...] = (32, 64, 128),
                 in_channels: int = 3, img_size: int = 64):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for c_out in channels:
            # bias=False: the following BatchNorm subtracts the mean, so a conv bias would be cancelled.
            layers += [nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c_out),
                       nn.LeakyReLU(0.2, inplace=True)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        side = img_size // 2 ** len(channels)
        if side * 2 ** len(channels) != img_size:
            raise ValueError(f"img_size {img_size} is not divisible by 2**{len(channels)}")
        self.feature_shape = (c_in, side, side)
        self.latent_dim = latent_dim
        # No activation on z: probes, t-SNE and traversals need the full signed code.
        self.fc = nn.Linear(math.prod(self.feature_shape), latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.features(x).flatten(1))


class ConvDecoder(nn.Module):
    """Mirror of ConvEncoder: linear expand, then transposed convs (k=4, s=2, p=1 doubles H and W).

    k=4 is divisible by s=2, so the transposed-conv overlap is uniform, which avoids checkerboard artifacts.
    """

    def __init__(self, latent_dim: int = 64, channels: tuple[int, ...] = (32, 64, 128),
                 out_channels: int = 3, img_size: int = 64):
        super().__init__()
        side = img_size // 2 ** len(channels)
        self.feature_shape = (channels[-1], side, side)
        self.latent_dim = latent_dim
        self.fc = nn.Sequential(nn.Linear(latent_dim, math.prod(self.feature_shape)),
                                nn.ReLU(inplace=True))
        layers: list[nn.Module] = []
        rev = list(reversed(channels))  # e.g. [128, 64, 32]
        for c_in, c_out in zip(rev[:-1], rev[1:]):
            layers += [nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True)]
        # Last layer keeps its bias (no BatchNorm after it); Sigmoid matches targets scaled to [0, 1].
        layers += [nn.ConvTranspose2d(rev[-1], out_channels, kernel_size=4, stride=2, padding=1),
                   nn.Sigmoid()]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv(self.fc(z).view(-1, *self.feature_shape))


class ConvAutoencoder(nn.Module):
    """Deterministic convolutional autoencoder: x -> z = encoder(x) -> x_hat = decoder(z)."""

    def __init__(self, latent_dim: int = 64, channels: tuple[int, ...] = (32, 64, 128)):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder(latent_dim, channels)
        self.decoder = ConvDecoder(latent_dim, channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encode(x)
        return {"recon": self.decode(z), "z": z}


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def expected_trainable_params(latent_dim: int) -> int:
    """Hand-derived count for the default channels (32, 64, 128); see the module docstring."""
    return 339_587 + 16_385 * latent_dim
