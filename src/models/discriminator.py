"""From-scratch CNN Discriminator for Milestone 2 Step 4 (VAE-GAN).

Strictly zero pretrained weights (no VGG, no LPIPS, no ImageNet features).
Architecture for 64x64x3 RGB inputs:
    Conv2d(3 -> 64,   k=4, s=2, p=1) + LeakyReLU(0.2)   [64x64 -> 32x32]
    Conv2d(64 -> 128, k=4, s=2, p=1) + LeakyReLU(0.2)   [32x32 -> 16x16]
    Conv2d(128 -> 256,k=4, s=2, p=1) + LeakyReLU(0.2)   [16x16 -> 8x8]
    Conv2d(256 -> 512,k=4, s=2, p=1) + LeakyReLU(0.2)   [8x8   -> 4x4]
    Flatten (512 * 4 * 4 = 8192) -> Linear(8192, 1)     [raw logit]

Parameter count (default bias=True, no BatchNorm):
    Conv1: 3*64*16 + 64       = 3,136
    Conv2: 64*128*16 + 128    = 131,200
    Conv3: 128*256*16 + 256   = 524,544
    Conv4: 256*512*16 + 512   = 2,097,664
    FC:    8192*1 + 1         = 8,193
    Total:                      2,764,737 (~2.76M params)
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn.utils import spectral_norm


class ConvDiscriminator(nn.Module):
    """DCGAN-style 4-layer stride-2 CNN discriminator returning raw logits."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, ...] = (64, 128, 256, 512),
        img_size: int = 64,
        use_spectral_norm: bool = True,
        use_batchnorm: bool = False,
        leaky_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_spectral_norm = use_spectral_norm
        self.use_batchnorm = use_batchnorm

        layers: list[nn.Module] = []
        c_in = in_channels
        for idx, c_out in enumerate(channels):
            conv = nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=True)
            if use_spectral_norm:
                conv = spectral_norm(conv)
            layers.append(conv)
            if not use_spectral_norm and use_batchnorm and idx > 0:
                layers.append(nn.BatchNorm2d(c_out))
            layers.append(nn.LeakyReLU(leaky_slope, inplace=True))
            c_in = c_out

        self.features = nn.Sequential(*layers)
        side = img_size // (2 ** len(channels))
        if side * (2 ** len(channels)) != img_size:
            raise ValueError(f"img_size {img_size} is not divisible by 2**{len(channels)}")
        flat_dim = c_in * side * side
        head = nn.Linear(flat_dim, 1, bias=True)
        if use_spectral_norm:
            head = spectral_norm(head)
        self.head = head

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw discriminator logits of shape (B, 1)."""
        h = self.features(x).flatten(1)
        return self.head(h)

    def predict_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Return P(real) in (0, 1) of shape (B, 1)."""
        return torch.sigmoid(self.forward(x))


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def expected_discriminator_params() -> int:
    """Exact trainable parameter count for default ConvDiscriminator (no BN)."""
    return 2_764_737
