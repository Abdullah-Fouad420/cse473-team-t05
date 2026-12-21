"""Unit tests for Milestone 2 Step 5 usefulness pipeline (zero label leakage & parity)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.m2_classifiers import SmallResNet
from src.models.vae import ConvVAE
from src.train_m2_usefulness import (
    build_optimizer,
    build_usefulness_arrays,
    eval_usefulness_run_on_test,
    fit_class_gaussians_10pct,
    generate_ratio1_samples,
    load_10pct_real_subset,
    prepare_ratio1_data_from_npz,
    train_usefulness_run,
)


def _make_synthetic_npz(
    path: Path,
    n_train: int = 200,
    n_10pct: int = 40,
    n_val: int = 20,
    n_test: int = 20,
    num_classes: int = 10,
    include_test: bool = True,
    poison_non10pct: bool = False,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    train_imgs = rng.integers(0, 256, size=(n_train, 64, 64, 3), dtype=np.uint8)
    train_lbls = np.arange(n_train, dtype=np.int64) % num_classes
    idx_10 = np.arange(n_10pct, dtype=np.int64)  # exactly 4 per class when n_10pct=40, num_classes=10

    if poison_non10pct:
        mask_90 = np.ones(n_train, dtype=bool)
        mask_90[idx_10] = False
        # Completely corrupt remaining 90% images and labels
        train_imgs[mask_90] = 255 - train_imgs[mask_90]
        train_lbls[mask_90] = (train_lbls[mask_90] + 5) % num_classes

    val_imgs = rng.integers(0, 256, size=(n_val, 64, 64, 3), dtype=np.uint8)
    val_lbls = np.arange(n_val, dtype=np.int64) % num_classes

    payload = {
        "train_images": train_imgs,
        "train_labels": train_lbls,
        "train_10pct_indices": idx_10,
        "val_images": val_imgs,
        "val_labels": val_lbls,
    }
    if include_test:
        payload["test_images"] = rng.integers(0, 256, size=(n_test, 64, 64, 3), dtype=np.uint8)
        payload["test_labels"] = np.arange(n_test, dtype=np.int64) % num_classes

    np.savez(path, **payload)
    return path


def _make_norm_stats(path: Path) -> Path:
    path.write_text(
        json.dumps({"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]}),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("cov_type", ["ledoit_wolf", "diagonal"])
def test_zero_label_leakage_poison_canary(tmp_path: Path, cov_type: str) -> None:
    """Corrupting the remaining 90% images & labels MUST NOT alter fitted Gaussians or samples."""
    clean_npz = _make_synthetic_npz(tmp_path / "clean.npz", poison_non10pct=False, seed=42)
    poison_npz = _make_synthetic_npz(tmp_path / "poison.npz", poison_non10pct=True, seed=42)

    torch.manual_seed(123)
    vae = ConvVAE(latent_dim=16, channels=(8, 16))
    vae.eval()

    out_clean = prepare_ratio1_data_from_npz(
        clean_npz, vae, device="cpu", cov_type=cov_type, seed=99, num_classes=10, batch_size=16
    )
    out_poison = prepare_ratio1_data_from_npz(
        poison_npz, vae, device="cpu", cov_type=cov_type, seed=99, num_classes=10, batch_size=16
    )

    assert np.array_equal(out_clean["idx_10"], out_poison["idx_10"])
    assert np.array_equal(out_clean["real_labels"], out_poison["real_labels"])
    assert np.allclose(out_clean["mu_10"], out_poison["mu_10"], atol=0.0)

    for c in range(10):
        mean_a, chol_a = out_clean["class_gaussians"][c]
        mean_b, chol_b = out_poison["class_gaussians"][c]
        assert np.array_equal(mean_a, mean_b)
        assert np.array_equal(chol_a, chol_b)

    assert np.array_equal(out_clean["syn_imgs"], out_poison["syn_imgs"])
    assert np.array_equal(out_clean["syn_labels"], out_poison["syn_labels"])


def test_real_dataset_10pct_counts_and_ratio1_balance() -> None:
    """Verify real dataset_64x64.npz yields 1,151 images (98 milk can) and exact 1:1 synthetic balance."""
    real_npz = Path("data/dataset_64x64.npz")
    if not real_npz.is_file():
        pytest.skip("data/dataset_64x64.npz not available")

    real_imgs, real_labels, idx_10 = load_10pct_real_subset(real_npz)
    assert len(idx_10) == 1151
    assert real_imgs.shape == (1151, 64, 64, 3)
    assert real_imgs.dtype == np.uint8
    assert int((real_labels == 6).sum()) == 98  # class 6 = milk can

    # Fast synthetic latent test at d=128 using real class counts
    rng = np.random.default_rng(42)
    fake_mu = rng.standard_normal((len(real_labels), 128))
    gaussians = fit_class_gaussians_10pct(fake_mu, real_labels, num_classes=10, cov_type="ledoit_wolf")
    assert len(gaussians) == 10
    for c, (mean_c, chol_c) in gaussians.items():
        assert mean_c.shape == (128,)
        assert chol_c.shape == (128, 128)
        assert np.all(np.isfinite(mean_c)) and np.all(np.isfinite(chol_c))

    torch.manual_seed(0)
    vae = ConvVAE(latent_dim=128, channels=(8, 16))
    syn_imgs, syn_labels, per_class = generate_ratio1_samples(
        vae, gaussians, real_labels, device="cpu", seed=42, batch_size=256
    )
    assert syn_imgs.shape == (1151, 64, 64, 3)
    assert syn_imgs.dtype == np.uint8
    assert len(syn_labels) == 1151
    assert per_class[6] == 98

    r1_imgs, r1_labels = build_usefulness_arrays(real_imgs, real_labels, ratio=1, syn_imgs=syn_imgs, syn_labels=syn_labels)
    assert r1_imgs.shape == (2302, 64, 64, 3)
    assert r1_labels.shape == (2302,)


def test_build_usefulness_arrays_rejects_imbalance() -> None:
    real_imgs = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    real_lbls = np.array([0, 0, 1, 1], dtype=np.int64)
    syn_imgs = np.zeros((4, 64, 64, 3), dtype=np.uint8)
    bad_syn_lbls = np.array([0, 0, 0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="per-class 1:1"):
        build_usefulness_arrays(real_imgs, real_lbls, ratio=1, syn_imgs=syn_imgs, syn_labels=bad_syn_lbls)


@pytest.mark.parametrize("opt_name", ["sgd_nesterov", "rmsprop", "adam", "nadam", "adamw"])
def test_all_five_optimisers_build_and_step(opt_name: str) -> None:
    model = SmallResNet(num_classes=10, channels=(4, 8, 8, 16), blocks_per_stage=(1, 1, 1, 1), dropout=0.0)
    opt = build_optimizer(model, optimizer_name=opt_name, lr=1e-3, weight_decay=1e-4)
    x = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 1], dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


def test_zero_test_leakage_and_smoke_train_eval(tmp_path: Path) -> None:
    """Training succeeds on an NPZ with NO TEST split; eval_usefulness_run_on_test updates JSON."""
    no_test_npz = _make_synthetic_npz(tmp_path / "no_test.npz", include_test=False, seed=11)
    with_test_npz = _make_synthetic_npz(tmp_path / "with_test.npz", include_test=True, seed=11)
    stats_path = _make_norm_stats(tmp_path / "norm_stats.json")

    cfg = {
        "data": {
            "image_size": 64,
            "dataset_npz_path": str(no_test_npz),
            "stats_path": str(stats_path),
        },
        "classifier": {
            "num_classes": 10,
            "batch_size": 8,
            "max_steps": 4,
            "eval_every_steps": 2,
            "early_stop_patience": 5,
        },
    }

    ckpt_dir = tmp_path / "ckpts"
    runs_dir = tmp_path / "runs"
    csv_path = tmp_path / "checkpoints.csv"
    csv_path.write_text("run_id,checkpoint,sha256\n", encoding="utf-8")

    # Ratio 0 smoke run (no test split exists in file!)
    r0 = train_usefulness_run(
        run_id="m2_s5_r0_s42",
        ratio=0,
        seed=42,
        arch="small_resnet",
        dropout=0.2,
        optimizer_name="adamw",
        lr=1e-3,
        weight_decay=1e-4,
        warmup_steps=1,
        config_path=cfg,
        ckpt_dir=ckpt_dir,
        runs_dir=runs_dir,
        checkpoints_csv=csv_path,
        device="cpu",
        verbose=False,
    )
    assert r0["final_metrics"]["steps_executed"] == 4
    assert (runs_dir / "m2_s5_r0_s42.json").is_file()

    # Ratio 1 smoke run using a tiny dummy ConvVAE
    torch.manual_seed(5)
    vae = ConvVAE(latent_dim=16, channels=(8, 16))
    r1 = train_usefulness_run(
        run_id="m2_s5_r1_s42",
        ratio=1,
        seed=42,
        arch="small_resnet",
        dropout=0.2,
        optimizer_name="adamw",
        lr=1e-3,
        weight_decay=1e-4,
        warmup_steps=1,
        config_path=cfg,
        generator_name="dummy_vae",
        cov_type="ledoit_wolf",
        ckpt_dir=ckpt_dir,
        runs_dir=runs_dir,
        checkpoints_csv=csv_path,
        device="cpu",
        verbose=False,
        _generator_override=vae,
    )
    rec1 = json.loads((runs_dir / "m2_s5_r1_s42.json").read_text(encoding="utf-8"))
    assert rec1["config"]["zero_label_leakage_10pct_only"] is True
    assert rec1["config"]["n_real"] == 40
    assert rec1["config"]["n_generated"] == 40
    assert rec1["config"]["n_train_total"] == 80

    # Verify checkpoints.csv kept 3-column schema
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["run_id", "checkpoint", "sha256"]
    assert len(rows) == 3

    # One-time TEST eval attaches test_acc / test_macro_f1
    test_res = eval_usefulness_run_on_test(
        run_id="m2_s5_r1_s42",
        ckpt_path=r1["best_ckpt_path"],
        config_path=cfg,
        data_path=with_test_npz,
        runs_dir=runs_dir,
        batch_size=8,
        device="cpu",
    )
    assert 0.0 <= test_res["test_acc"] <= 1.0
    rec1_after = json.loads((runs_dir / "m2_s5_r1_s42.json").read_text(encoding="utf-8"))
    assert "test_macro_f1" in rec1_after["final_metrics"]
    assert "test_acc" in rec1_after["final_metrics"]
