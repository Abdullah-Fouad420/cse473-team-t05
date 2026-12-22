"""Unit tests for src/eval_checkpoint.py across all M1 and M2 checkpoint families."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.eval_checkpoint import build_model_from_checkpoint, evaluate_autoencoder
from src.models.m2_classifiers import build_m2_classifier
from src.models.vae import ConvVAE
from src.utils.tracking import CheckpointManager


def test_eval_checkpoint_supports_m2_step5_classifier(tmp_path: Path) -> None:
    """Step 5 usefulness checkpoints (model_type='m2_step5_classifier') load without overrides."""
    model = build_m2_classifier("small_resnet", num_classes=10, dropout=0.2)
    ckpt_path = tmp_path / "m2_s5_r0_s42" / "best_ckpt.pt"
    mgr = CheckpointManager(checkpoints_csv=str(tmp_path / "checkpoints.csv"))
    mgr.save(
        path=ckpt_path,
        model=model,
        model_type="m2_step5_classifier",
        model_kwargs={"arch": "small_resnet", "num_classes": 10, "dropout": 0.2},
        extra={"arch": "small_resnet", "normalize": True, "ratio": 0, "seed": 42},
    )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rebuilt, mtype = build_model_from_checkpoint(ckpt)
    assert mtype == "m2_step5_classifier"
    rebuilt.eval()
    with torch.no_grad():
        logits = rebuilt(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, 10)


def test_eval_checkpoint_supports_m1_convvae_and_vaegan_generator(tmp_path: Path) -> None:
    """M1 ConvVAE ('model'+'config') and Step 4 VAE-GAN ('model_state_dict'+'init_ckpt') auto-detect and evaluate."""
    vae = ConvVAE(latent_dim=32, channels=(32, 64, 128))

    # M1 ConvVAE checkpoint layout
    m1_vae_path = tmp_path / "vae_run5_beta4" / "last_ckpt.pt"
    m1_vae_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": vae.state_dict(),
            "epoch": 30,
            "config": {"latent_dim": 32, "beta": 4.0, "channels": [32, 64, 128]},
        },
        m1_vae_path,
    )
    m1_ckpt = torch.load(m1_vae_path, map_location="cpu", weights_only=False)
    rebuilt_vae, mtype_vae = build_model_from_checkpoint(m1_ckpt)
    assert mtype_vae == "vae"
    assert isinstance(rebuilt_vae, ConvVAE)

    # Step 4 VAE-GAN generator checkpoint layout
    gan_path = tmp_path / "stable_sn_ttur" / "vaegan_generator.pt"
    gan_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_id": "stable_sn_ttur",
            "model_state_dict": vae.state_dict(),
            "latent_dim": 32,
            "beta": 4.0,
            "channels": [32, 64, 128],
            "init_ckpt": "checkpoints/vae/vae_run5_beta4/last_ckpt.pt",
            "status": "stable",
        },
        gan_path,
    )
    gan_ckpt = torch.load(gan_path, map_location="cpu", weights_only=False)
    rebuilt_gan, mtype_gan = build_model_from_checkpoint(gan_ckpt)
    assert mtype_gan == "vaegan"
    assert isinstance(rebuilt_gan, ConvVAE)

    # Evaluate deterministic MSE + PSNR on [0, 1] synthetic batch
    imgs = torch.rand(4, 3, 64, 64)
    labels = torch.zeros(4, dtype=torch.long)
    loader = DataLoader(TensorDataset(imgs, labels), batch_size=2)
    metrics_vae = evaluate_autoencoder(rebuilt_vae, loader, torch.device("cpu"))
    metrics_gan = evaluate_autoencoder(rebuilt_gan, loader, torch.device("cpu"))
    assert "recon_mse" in metrics_vae and "psnr_db" in metrics_vae
    assert metrics_vae["recon_mse"] == metrics_gan["recon_mse"]
    assert metrics_vae["psnr_db"] == metrics_gan["psnr_db"]
    assert metrics_vae["num_samples"] == 4
