"""Milestone 2 Step 1: Three distinct 64x64 classifiers built from scratch (Team T05 — Amr).

All architectures are initialized from random weights (zero pretrained weights), accept
normalized (B, 3, 64, 64) RGB tensors, and output raw (B, num_classes) logits:
  1. SmallResNet      : 3x3 stride-1 stem + 4 stages of 2 BasicBlocks (32->64->128->256) + GAP -> Linear(256, 10)
  2. SmallMobileNetV2 : 3x3 stride-1 stem + MBConv inverted residual blocks (ReLU6) + GAP -> Linear(320, 10)
  3. SmallViT         : 8x8 patch projection (64 tokens) + [CLS] + pos_embed + 6 Pre-LN encoder layers -> Linear(192, 10)

Factory entry point for Steps 1, 2, and 5:
    model = build_m2_classifier("small_resnet", num_classes=10, dropout=0.1)
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. SmallResNet (Residual CNN adapted for 64x64 inputs)
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    """Standard 2-layer 3x3 residual block with BatchNorm + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class SmallResNet(nn.Module):
    """Compact ResNet-18-style residual CNN adapted to 64x64 RGB images.

    Preserves 64x64 resolution in the stem (3x3 stride-1, no maxpool), then applies
    4 stages of 2 BasicBlocks (32 -> 64 -> 128 -> 256) down to 8x8 before GAP.
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: Sequence[int] = (32, 64, 128, 256),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        dropout: float = 0.0,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if len(channels) != 4 or len(blocks_per_stage) != 4:
            raise ValueError("SmallResNet expects 4 stages for channels and blocks_per_stage.")

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(channels[0], channels[0], blocks_per_stage[0], stride=1)
        self.stage2 = self._make_stage(channels[0], channels[1], blocks_per_stage[1], stride=2)
        self.stage3 = self._make_stage(channels[1], channels[2], blocks_per_stage[2], stride=2)
        self.stage4 = self._make_stage(channels[2], channels[3], blocks_per_stage[3], stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(channels[-1], num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)       # (B, 32, 64, 64)
        x = self.stage1(x)     # (B, 32, 64, 64)
        x = self.stage2(x)     # (B, 64, 32, 32)
        x = self.stage3(x)     # (B, 128, 16, 16)
        x = self.stage4(x)     # (B, 256, 8, 8)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


# ---------------------------------------------------------------------------
# 2. SmallMobileNetV2 (Efficient CNN with MBConv inverted residual blocks)
# ---------------------------------------------------------------------------
class InvertedResidual(nn.Module):
    """MobileNetV2 MBConv block: 1x1 expand -> 3x3 depthwise -> 1x1 linear bottleneck."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        expand_ratio: int,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden_dim),
                    nn.ReLU6(inplace=True),
                ]
            )
        # Depthwise 3x3 convolution
        layers.extend(
            [
                nn.Conv2d(
                    hidden_dim,
                    hidden_dim,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden_dim,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                # Linear bottleneck (1x1 pointwise, NO final nonlinearity)
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res_connect:
            return x + out
        return out


class SmallMobileNetV2(nn.Module):
    """Compact MobileNetV2-style efficient CNN adapted for 64x64 RGB images.

    Uses a 3x3 stride-1 stem, ReLU6 MBConv inverted residual blocks with linear
    bottlenecks, 1x1 expansion to 320 channels, GAP, Dropout, and Linear(320, num_classes).
    """

    # (expand_ratio, out_channels, num_blocks, stride)
    DEFAULT_CONFIG: Tuple[Tuple[int, int, int, int], ...] = (
        (1, 16, 1, 1),   # 64x64
        (6, 24, 2, 2),   # 32x32
        (6, 32, 3, 2),   # 16x16
        (6, 64, 3, 2),   # 8x8
        (6, 96, 2, 1),   # 8x8
        (6, 160, 2, 2),  # 4x4
    )

    def __init__(
        self,
        num_classes: int = 10,
        last_channels: int = 320,
        dropout: float = 0.1,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        stem_channels = 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU6(inplace=True),
        )

        blocks: list[nn.Module] = []
        c_in = stem_channels
        for t, c_out, n, s in self.DEFAULT_CONFIG:
            for i in range(n):
                stride = s if i == 0 else 1
                blocks.append(InvertedResidual(c_in, c_out, stride=stride, expand_ratio=t))
                c_in = c_out
        self.blocks = nn.Sequential(*blocks)

        self.head_conv = nn.Sequential(
            nn.Conv2d(c_in, last_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(last_channels),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(last_channels, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


# ---------------------------------------------------------------------------
# 3. SmallViT (Vision Transformer adapted for 64x64 inputs, 8x8 patches)
# ---------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention for Vision Transformer encoder blocks."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(p=dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, H, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj_drop(self.proj(out))


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer block: LN -> MHSA -> residual -> LN -> GELU MLP -> residual."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(p=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SmallViT(nn.Module):
    """Compact Vision Transformer for 64x64 RGB images using 8x8 patches (64 tokens).

    Pipeline: 8x8 patch projection -> prepend learnable [CLS] token + add learnable
    positional embeddings (65 tokens) -> 6 Pre-LN Transformer encoder layers ->
    final LayerNorm on [CLS] -> Dropout -> Linear(embed_dim, num_classes).
    """

    def __init__(
        self,
        num_classes: int = 10,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  # 64 for 64x64 with 8x8 patches

        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        self.blocks = nn.Sequential(
            *[
                TransformerEncoderBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head_drop = nn.Dropout(p=dropout)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # (B, 3, 64, 64) -> (B, embed_dim, 8, 8) -> (B, 64, embed_dim)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, tokens], dim=1)  # (B, 65, embed_dim)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        cls_out = self.norm(x[:, 0])
        return self.head(self.head_drop(cls_out))


# ---------------------------------------------------------------------------
# Factory & Parameter Counter (Shared interface for Steps 1, 2, and 5)
# ---------------------------------------------------------------------------
ARCH_REGISTRY = {
    "small_resnet": SmallResNet,
    "small_mobilenetv2": SmallMobileNetV2,
    "small_vit": SmallViT,
}

ARCH_ALIASES = {
    "resnet": "small_resnet",
    "mobilenet": "small_mobilenetv2",
    "mobilenetv2": "small_mobilenetv2",
    "vit": "small_vit",
}


def canonical_arch_name(arch: str) -> str:
    """Resolve architecture name or alias to its canonical registry key."""
    key = arch.strip().lower()
    key = ARCH_ALIASES.get(key, key)
    if key not in ARCH_REGISTRY:
        raise ValueError(
            f"Unknown M2 classifier architecture {arch!r}; choose from {list(ARCH_REGISTRY)}"
        )
    return key


def build_m2_classifier(arch: str, **kwargs: Any) -> nn.Module:
    """Instantiate one of the three Milestone 2 Step 1 scratch classifiers."""
    canonical = canonical_arch_name(arch)
    return ARCH_REGISTRY[canonical](**kwargs)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return total (or trainable-only) scalar parameter count of a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
