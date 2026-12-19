"""Unit tests for Milestone 2 Step 1 scratch classifiers & trainer (Team T05 — Amr).

Run: python -m pytest -s tests/test_m2_classifiers.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.models.m2_classifiers import (
    SmallMobileNetV2,
    SmallResNet,
    SmallViT,
    build_m2_classifier,
    count_parameters,
)
from src.train_m2_classifier import load_m2_checkpoint, train_m2_classifier

EXPECTED_PARAMS = {
    "small_resnet": 2_797_610,
    "small_mobilenetv2": 900_298,
    "small_vit": 2_721_226,
}


@pytest.mark.parametrize("arch", ["small_resnet", "small_mobilenetv2", "small_vit"])
def test_forward_shapes_and_eval_b1(arch: str) -> None:
    """Every Step 1 classifier maps (B, 3, 64, 64) -> (B, 10) in both train and eval(B=1)."""
    model = build_m2_classifier(arch, num_classes=10, dropout=0.1)

    model.train()
    x_batch = torch.randn(4, 3, 64, 64)
    logits = model(x_batch)
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()

    model.eval()
    with torch.no_grad():
        x_single = torch.randn(1, 3, 64, 64)
        logits_single = model(x_single)
    assert logits_single.shape == (1, 10)
    assert torch.isfinite(logits_single).all()


@pytest.mark.parametrize("arch", ["small_resnet", "small_mobilenetv2", "small_vit"])
def test_finite_gradients_to_all_parameters(arch: str) -> None:
    """Every trainable parameter must receive a non-None, finite gradient on backward."""
    torch.manual_seed(0)
    model = build_m2_classifier(arch, num_classes=10, dropout=0.1).train()
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 3, 7, 9], dtype=torch.long)

    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.requires_grad, f"{arch}: parameter {name} is unexpectedly frozen"
        assert p.grad is not None, f"{arch}: missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"{arch}: non-finite gradient for {name}"


@pytest.mark.parametrize("arch,expected", list(EXPECTED_PARAMS.items()))
def test_exact_parameter_counts(arch: str, expected: int) -> None:
    """Verify exact trainable/total parameter counts and MobileNetV2 efficiency trade-off."""
    model = build_m2_classifier(arch, num_classes=10)
    n_train = count_parameters(model, trainable_only=True)
    n_total = count_parameters(model, trainable_only=False)
    assert n_train == n_total == expected


def test_efficiency_and_vit_token_contract() -> None:
    """MobileNetV2 has < 40% the params of SmallResNet; SmallViT uses 64 patches + 1 CLS = 65 tokens."""
    resnet = SmallResNet(num_classes=10)
    mobilenet = SmallMobileNetV2(num_classes=10)
    vit = SmallViT(num_classes=10)

    assert count_parameters(mobilenet) < 0.40 * count_parameters(resnet)
    assert vit.num_patches == 64
    assert vit.pos_embed.shape == (1, 65, 192)


def test_factory_aliases_and_invalid_arch() -> None:
    assert isinstance(build_m2_classifier("resnet"), SmallResNet)
    assert isinstance(build_m2_classifier("mobilenetv2"), SmallMobileNetV2)
    assert isinstance(build_m2_classifier("vit"), SmallViT)
    with pytest.raises(ValueError):
        build_m2_classifier("nonexistent_model")


@pytest.mark.parametrize("arch", ["small_resnet", "small_mobilenetv2", "small_vit"])
def test_train_m2_classifier_smoke_zero_test_leakage(tmp_path: Path, arch: str) -> None:
    """End-to-end training smoke test on synthetic .npz WITHOUT test arrays + checkpoint reload."""
    rng = np.random.default_rng(42)
    npz_path = tmp_path / "dataset.npz"
    train_labels = np.tile(np.arange(10, dtype=np.int64), 2)
    val_labels = np.tile(np.arange(10, dtype=np.int64), 1)
    np.savez(
        npz_path,
        train_images=rng.integers(0, 256, size=(len(train_labels), 64, 64, 3), dtype=np.uint8),
        train_labels=train_labels,
        val_images=rng.integers(0, 256, size=(len(val_labels), 64, 64, 3), dtype=np.uint8),
        val_labels=val_labels,
    )

    stats_path = tmp_path / "norm_stats.json"
    stats_path.write_text(json.dumps({"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}), encoding="utf-8")

    cfg_path = tmp_path / "base.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "data": {"image_size": 64, "channels": 3, "dataset_npz_path": str(npz_path), "stats_path": str(stats_path)},
                "classifier": {"num_classes": 10, "batch_size": 8, "max_steps": 4, "eval_every_steps": 2, "early_stop_patience": 5},
            }
        ),
        encoding="utf-8",
    )

    res = train_m2_classifier(
        run_id=f"smoke_{arch}",
        arch=arch,
        config_path=cfg_path,
        normalize=True,
        seed=42,
        lr=1e-3,
        dropout=0.1,
        warmup_steps=1,
        max_steps=4,
        eval_every_steps=2,
        patience=0,
        batch_size=8,
        ckpt_dir=tmp_path / "ckpts",
        runs_dir=tmp_path / "runs",
        checkpoints_csv=tmp_path / "checkpoints.csv",
        device="cpu",
        verbose=False,
    )

    assert res["final_metrics"]["steps_executed"] == 4
    assert res["final_metrics"]["total_params"] == EXPECTED_PARAMS[arch]
    assert Path(res["best_ckpt_path"]).is_file()

    reloaded, ckpt = load_m2_checkpoint(res["best_ckpt_path"], device="cpu")
    assert ckpt["model_type"] == "m2_classifier"
    assert ckpt["extra"]["normalize"] is True
    reloaded.eval()
    with torch.no_grad():
        out = reloaded(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10)
