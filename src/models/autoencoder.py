from typing import Dict
import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    """Maps (B, 3, 64, 64) -> latent vector z of shape (B, latent_dim)."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implemented in Step 2")


class ConvDecoder(nn.Module):
    """Maps latent vector z of shape (B, latent_dim) -> (B, 3, 64, 64)."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Implemented in Step 2")


class ConvAutoencoder(nn.Module):
    """Modular Convolutional Autoencoder for Milestone 1."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.encoder = ConvEncoder(latent_dim=latent_dim)
        self.decoder = ConvDecoder(latent_dim=latent_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encode(x)
        recon = self.decode(z)
        return {"recon": recon, "z": z}