"""Unit tests for ConvVAE, ELBO/KL math, classifier parity, and Step 2 trainer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.distributions import Normal, kl_divergence

from src.models.autoencoder import count_trainable_params
from src.models.classifiers import EncoderClassifier, LinearProbe
from src.models.vae import (
    ConvVAE,
    VAEFeatureEncoder,
    expected_vae_trainable_params,
    vae_elbo_loss,
)
from src.train_vae import train_vae_run


@pytest.mark.parametrize("latent_dim", [32, 64, 128])
def test_vae_shapes_output_range_and_param_counts(latent_dim: int) -> None:
    model = ConvVAE(latent_dim=latent_dim, channels=(32, 64, 128))
    assert count_trainable_params(model) == expected_vae_trainable_params(latent_dim)

    x = torch.rand(4, 3, 64, 64)
    out = model(x)
    assert out["recon"].shape == (4, 3, 64, 64)
    assert out["mu"].shape == (4, latent_dim)
    assert out["logvar"].shape == (4, latent_dim)
    assert out["z"].shape == (4, latent_dim)
    assert float(out["recon"].detach().min()) >= 0.0
    assert float(out["recon"].detach().max()) <= 1.0


def test_vae_feature_encoder_exact_classifier_parity() -> None:
    vae = ConvVAE(latent_dim=128, channels=(32, 64, 128))
    feat_enc = VAEFeatureEncoder(vae.encoder)
    clf = EncoderClassifier(feat_enc, LinearProbe(128, 10))
    assert count_trainable_params(clf) == 1_215_818


def test_reparameterization_gradient_flow_to_mu_and_logvar() -> None:
    model = ConvVAE(latent_dim=16)
    x = torch.rand(4, 3, 64, 64)
    out = model(x, sample=True)
    losses = vae_elbo_loss(out["recon"], x, out["mu"], out["logvar"], beta=1.0)
    losses["loss"].backward()
    assert model.encoder.fc_mu.weight.grad is not None
    assert model.encoder.fc_logvar.weight.grad is not None
    assert float(model.encoder.fc_mu.weight.grad.abs().sum()) > 0.0
    assert float(model.encoder.fc_logvar.weight.grad.abs().sum()) > 0.0


def test_analytical_kl_matches_torch_distributions() -> None:
    torch.manual_seed(0)
    mu = torch.randn(8, 32)
    logvar = torch.randn(8, 32).clamp(-5.0, 5.0)
    recon = torch.rand(8, 3, 64, 64)
    x = torch.rand(8, 3, 64, 64)

    losses = vae_elbo_loss(recon, x, mu, logvar, beta=1.0)
    q = Normal(mu, torch.exp(0.5 * logvar))
    p = Normal(torch.zeros_like(mu), torch.ones_like(mu))
    expected_kl = kl_divergence(q, p).sum(dim=1).mean()
    assert torch.allclose(losses["kl"], expected_kl, atol=1e-5)


def test_train_vae_synthetic_smoke_no_test_leakage(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    npz_path = tmp_path / "syn.npz"
    np.savez(
        npz_path,
        train_images=rng.integers(0, 256, size=(40, 64, 64, 3), dtype=np.uint8),
        train_labels=np.tile(np.arange(10, dtype=np.int64), 4),
        val_images=rng.integers(0, 256, size=(20, 64, 64, 3), dtype=np.uint8),
        val_labels=np.tile(np.arange(10, dtype=np.int64), 2),
    )
    cfg = {
        "latent_dim": 16,
        "beta": 1.0,
        "kl_warmup_epochs": 2,
        "epochs": 2,
        "batch_size": 16,
        "lr": 1e-3,
        "seed": 42,
        "channels": [32, 64, 128],
    }
    res = train_vae_run(
        run_id="smoke_vae",
        cfg=cfg,
        data_path=npz_path,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        checkpoints_csv=tmp_path / "ckpts.csv",
        device="cpu",
        verbose=False,
    )
    assert res["status"] == "finished"
    assert res["epochs_done"] == 2
    assert np.isfinite(res["final_val_mse"])
    assert np.isfinite(res["final_val_kl"])
