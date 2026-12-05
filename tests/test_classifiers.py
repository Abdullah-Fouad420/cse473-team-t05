"""Unit tests for Step 4A classifiers and shared trainer (Team T05 — Amr).

Run: python -m pytest tests/test_classifiers.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.eval_checkpoint import build_model_from_checkpoint, verify_checkpoint_hash
from src.models.autoencoder import ConvAutoencoder, ConvEncoder, count_trainable_params
from src.models.classifiers import EncoderClassifier, LinearProbe, MLPProbe
from src.train_classifier import train_classifier


def _make_synthetic_dataset(npz_path: Path, n_train: int = 40, n_val: int = 20) -> None:
    """Create a tiny synthetic 64x64 uint8 .npz without TEST arrays (verifies zero TEST leakage)."""
    rng = np.random.default_rng(42)
    train_labels = np.tile(np.arange(10, dtype=np.int64), n_train // 10)
    val_labels = np.tile(np.arange(10, dtype=np.int64), n_val // 10)
    # 10% stratified subset: 1 sample per class (10 samples total)
    train_10pct_indices = np.arange(10, dtype=np.int64)
    np.savez(
        npz_path,
        train_images=rng.integers(0, 256, size=(len(train_labels), 64, 64, 3), dtype=np.uint8),
        train_labels=train_labels,
        train_10pct_indices=train_10pct_indices,
        val_images=rng.integers(0, 256, size=(len(val_labels), 64, 64, 3), dtype=np.uint8),
        val_labels=val_labels,
    )


def _make_synthetic_config(cfg_path: Path, npz_path: Path) -> None:
    cfg = {
        "team": "T05",
        "seed": 42,
        "data": {
            "image_size": 64,
            "channels": 3,
            "dataset_npz_path": str(npz_path),
            "stats_path": "configs/norm_stats.json",
        },
        "classifier": {
            "num_classes": 10,
            "batch_size": 8,
            "max_steps": 6,
            "eval_every_steps": 3,
            "early_stop_patience": 5,
            "low_label_seeds": [42, 123, 456],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _make_synthetic_ae_ckpt(ckpt_path: Path, latent_dim: int = 128, key: str = "model") -> ConvAutoencoder:
    """Create a synthetic ConvAutoencoder checkpoint with non-trivial BatchNorm running stats."""
    torch.manual_seed(7)
    ae = ConvAutoencoder(latent_dim=latent_dim, channels=(32, 64, 128))
    # Run one train forward pass so BatchNorm running_mean / running_var are non-default.
    ae.train()
    _ = ae(torch.rand(4, 3, 64, 64))
    ae.eval()

    payload = {
        key: ae.state_dict(),
        "config": {"latent_dim": latent_dim, "channels": [32, 64, 128]},
    }
    torch.save(payload, ckpt_path)
    return ae


def test_exact_parameter_counts() -> None:
    """Verify exact trainable parameter counts for probes and full EncoderClassifier."""
    lin = LinearProbe(128, 10)
    mlp = MLPProbe(128, 128, 10)
    mlp_drop = MLPProbe(128, 128, 10, dropout=0.3)
    full = EncoderClassifier(ConvEncoder(128), LinearProbe(128, 10))

    assert count_trainable_params(lin) == 1_290
    assert count_trainable_params(mlp) == 17_802
    assert count_trainable_params(mlp_drop) == 17_802
    # ConvEncoder(128): conv+BN (165,824) + fc (1,048,704) = 1,214,528; + LinearProbe(128, 10) (1,290) = 1,215,818
    assert count_trainable_params(full) == 1_215_818


@pytest.mark.parametrize("mode,dropout", [("frozen_linear", 0.0), ("frozen_mlp", 0.25)])
def test_frozen_modes_preserve_encoder_weights_and_bn_buffers(
    tmp_path: Path, mode: str, dropout: float
) -> None:
    """Frozen probes must leave every encoder weight AND BatchNorm buffer bit-identical."""
    npz_path = tmp_path / "dataset.npz"
    cfg_path = tmp_path / "base.yaml"
    ae_ckpt_path = tmp_path / "last_ckpt.pt"
    _make_synthetic_dataset(npz_path)
    _make_synthetic_config(cfg_path, npz_path)
    ae = _make_synthetic_ae_ckpt(ae_ckpt_path, latent_dim=128, key="model")

    init_enc_sd = {k: v.detach().cpu().clone() for k, v in ae.encoder.state_dict().items()}

    result = train_classifier(
        run_id=f"test_{mode}",
        mode=mode,
        ae_ckpt=ae_ckpt_path,
        config_path=cfg_path,
        label_fraction=1.0,
        seed=42,
        lr=1e-2,
        dropout=dropout,
        hidden_dim=128,
        max_steps=6,
        eval_every_steps=3,
        patience=0,
        batch_size=8,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        checkpoints_csv=tmp_path / "checkpoints.csv",
        device="cpu",
        verbose=False,
    )

    best_ckpt_path = Path(result["best_ckpt_path"])
    assert best_ckpt_path.is_file()

    # Load through src.eval_checkpoint.build_model_from_checkpoint to verify full compatibility
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["model_type"] == "encoder_classifier"
    loaded_model, _ = build_model_from_checkpoint(ckpt)
    loaded_enc_sd = loaded_model.encoder.state_dict()

    # Every single encoder parameter AND BatchNorm buffer (running_mean, running_var, num_batches_tracked)
    # must be bit-for-bit identical to the initial AE checkpoint.
    assert set(loaded_enc_sd.keys()) == set(init_enc_sd.keys())
    for name, init_tensor in init_enc_sd.items():
        assert torch.equal(loaded_enc_sd[name], init_tensor), f"Frozen encoder state drifted: {name}"

    # Verify (B, 3, 64, 64) -> (B, 10) logits through loaded model
    loaded_model.eval()
    with torch.no_grad():
        logits = loaded_model(torch.rand(4, 3, 64, 64))
    assert logits.shape == (4, 10)

    # Verify SHA-256 registration and RunLogger output
    verify_checkpoint_hash(best_ckpt_path, tmp_path / "checkpoints.csv")
    run_json = json.loads((tmp_path / "runs" / f"test_{mode}.json").read_text(encoding="utf-8"))
    assert run_json["status"] == "completed"
    assert run_json["config"]["normalize"] is False
    expected_trainable = 1_290 if mode == "frozen_linear" else 17_802
    assert run_json["final_metrics"]["trainable_params"] == expected_trainable


def test_finetune_updates_encoder_and_runs_exact_step_budget_at_10pct(tmp_path: Path) -> None:
    """Fine-tuning at 10% labels updates encoder weights and loops epochs to hit exact max_steps."""
    npz_path = tmp_path / "dataset.npz"
    cfg_path = tmp_path / "base.yaml"
    ae_ckpt_path = tmp_path / "ae_alt_ckpt.pt"
    _make_synthetic_dataset(npz_path, n_train=40, n_val=20)
    _make_synthetic_config(cfg_path, npz_path)
    # Also test fallback state['model_state_dict'] checkpoint key here
    ae = _make_synthetic_ae_ckpt(ae_ckpt_path, latent_dim=128, key="model_state_dict")

    init_enc_sd = {k: v.detach().cpu().clone() for k, v in ae.encoder.state_dict().items()}

    # 10% subset has 10 samples; batch_size=8 => 2 steps/epoch.
    # Running max_steps=7 forces >= 3 full epoch rollovers automatically.
    result = train_classifier(
        run_id="test_finetune_10pct",
        mode="finetune",
        ae_ckpt=ae_ckpt_path,
        config_path=cfg_path,
        label_fraction=0.1,
        seed=123,
        lr=1e-2,
        encoder_lr_mult=0.1,
        weight_decay=1e-4,
        max_steps=7,
        eval_every_steps=3,
        patience=0,  # disable early stopping to verify exact max_steps budget
        batch_size=8,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        checkpoints_csv=tmp_path / "checkpoints.csv",
        device="cpu",
        verbose=False,
    )

    metrics = result["final_metrics"]
    assert metrics["steps_executed"] == 7
    assert metrics["epochs_completed"] >= 3
    assert metrics["trainable_params"] == 1_215_818

    best_ckpt_path = Path(result["best_ckpt_path"])
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["model_type"] == "encoder_classifier"
    assert ckpt["model_kwargs"]["head_type"] == "linear"
    assert ckpt["model_kwargs"]["latent_dim"] == 128

    loaded_model, _ = build_model_from_checkpoint(ckpt)
    loaded_enc_sd = loaded_model.encoder.state_dict()

    # Confirm encoder weights actually updated during end-to-end fine-tuning
    changed_params = [
        name
        for name, init_t in init_enc_sd.items()
        if init_t.is_floating_point() and not torch.equal(loaded_enc_sd[name], init_t)
    ]
    assert len(changed_params) > 0, "Expected fine-tuning to update encoder parameters"

    # Verify forward pass shape on raw (B, 3, 64, 64) images
    loaded_model.eval()
    with torch.no_grad():
        logits = loaded_model(torch.rand(5, 3, 64, 64))
    assert logits.shape == (5, 10)
