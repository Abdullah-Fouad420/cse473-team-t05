import torch
import torch.nn as nn


class LinearProbe(nn.Module):
    """Single linear layer on frozen latent vector z: (B, D) -> (B, 10)."""

    def __init__(self, latent_dim: int, num_classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class MLPProbe(nn.Module):
    """1-hidden-layer MLP on frozen latent vector z: (B, D) -> (B, 10)."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 128,
        num_classes: int = 10,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class EncoderClassifier(nn.Module):
    """Wraps a ConvEncoder + classification head: (B, 3, 64, 64) -> (B, 10)."""

    def __init__(self, encoder: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))