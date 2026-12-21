"""Milestone 2 Step 5: Usefulness of generated images at 10% labels (Team T05 — Habib).

Scientific Rules Enforced:
  1. ZERO LABEL LEAKAGE (Slide 37):
     - The generator (M1 ConvVAE or Step 4 VAE-GAN) may have been trained unlabeled on 100% TRAIN.
     - Per-class latent Gaussians used to generate synthetic images for Ratio 1 MUST be fitted
       STRICTLY on the labelled 10% encoder posterior means mu (train_10pct_indices, 1,151 images;
       ~115/class, 98 for milk can) using Ledoit-Wolf shrinkage or diagonal covariance.
     - The remaining 90% labels are NEVER read, indexed, or passed to any supervised component.
  2. Controlled Parity:
     - Trains the winning Step 1/2 classifier architecture + winning Step 2 optimiser setting
       from random initialization across identical max_steps=3000, batch_size=128,
       eval_every_steps=100, early_stop_patience=5 (on VAL Macro-F1), TRAIN-only z-score
       normalization (configs/norm_stats.json), and shared M1 augmentations.
     - Ratio 0: 10% real images only (~1,151 images).
     - Ratio 1: 10% real + 1 generated image per real image (~1,151 real + ~1,151 generated,
       exact 1:1 count per class = ~2,302 images).
     - 3 seeds (42, 123, 456) per ratio = 6 runs total.
  3. Zero TEST Leakage:
     - TEST split is NEVER loaded during training. Evaluate TEST strictly ONCE per finalized
       checkpoint via --eval-test (or --eval-test-after at the end of --run-suite).
  4. Input Scaling Parity:
     - Generators (ConvVAE / VAE-GAN) encode & decode float32 RGB tensors in [0, 1] (NO z-score).
     - Generated samples are quantized to uint8 NHWC (64, 64, 3) and concatenated with real uint8
       images so BOTH pass through the exact same ImageNetSubsetDataset + train_tf normalization
       and augmentation pipeline.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data.dataset import ImageNetSubsetDataset, build_transforms, load_norm_stats
from src.models.m2_classifiers import (
    ARCH_REGISTRY,
    build_m2_classifier,
    canonical_arch_name,
    count_parameters,
)
from src.train_m2_classifier import (
    build_warmup_cosine_scheduler,
    evaluate_loader,
    load_m2_checkpoint,
    set_seed,
)
from src.train_vaegan import load_m1_vae
from src.utils.tracking import CheckpointManager, RunLogger, compute_sha256

DEFAULT_SEEDS: Tuple[int, ...] = (42, 123, 456)
DEFAULT_RATIOS: Tuple[int, ...] = (0, 1)


# ---------------------------------------------------------------------------
# Strict 10%-Only Data Loading (Zero Label Leakage Contract)
# ---------------------------------------------------------------------------
def load_10pct_real_subset(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load strictly the labelled 10% subset using train_10pct_indices.

    Never returns or exposes the remaining 90% labels to any downstream caller.
    Returns (imgs_10pct_uint8, labels_10pct_int64, idx_10_int64).
    """
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=False) as data:
        idx_10 = np.asarray(data["train_10pct_indices"], dtype=np.int64).copy()
        imgs_10 = np.asarray(data["train_images"][idx_10], dtype=np.uint8).copy()
        labels_10 = np.asarray(data["train_labels"][idx_10], dtype=np.int64).copy()
    return imgs_10, labels_10, idx_10


def load_val_split(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load VAL images and labels from dataset_64x64.npz (never reads TEST)."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        val_imgs = np.asarray(data["val_images"], dtype=np.uint8).copy()
        val_lbls = np.asarray(data["val_labels"], dtype=np.int64).copy()
    return val_imgs, val_lbls


def load_test_split(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load TEST split ONLY for one-time final evaluation of finalized models."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        test_imgs = np.asarray(data["test_images"], dtype=np.uint8).copy()
        test_lbls = np.asarray(data["test_labels"], dtype=np.int64).copy()
    return test_imgs, test_lbls


# ---------------------------------------------------------------------------
# Latent Encoding, 10%-Only Per-Class Gaussians & Synthetic Generation
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_mu_no_aug(
    generator: nn.Module,
    imgs_uint8: np.ndarray,
    device: torch.device | str,
    batch_size: int = 256,
) -> np.ndarray:
    """Encode uint8 NHWC images in [0, 1] (NO augmentation, NO z-score) -> posterior means mu."""
    if imgs_uint8.ndim != 4 or imgs_uint8.shape[-1] != 3:
        raise ValueError(f"Expected NHWC uint8 RGB images, got shape {imgs_uint8.shape}")
    if len(imgs_uint8) == 0:
        raise ValueError("Cannot encode empty image array.")

    torch_device = torch.device(device)
    generator.eval()
    mus: List[np.ndarray] = []

    for start in range(0, len(imgs_uint8), batch_size):
        batch_np = imgs_uint8[start : start + batch_size]
        x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().div_(255.0).to(torch_device)
        if hasattr(generator, "encode_params"):
            mu, _logvar = generator.encode_params(x)
        else:
            mu = generator.encode(x, sample=False)
        mu_np = mu.detach().cpu().numpy().astype(np.float64, copy=False)
        if not np.all(np.isfinite(mu_np)):
            raise ValueError("Encountered non-finite values in encoded posterior means mu.")
        mus.append(mu_np)

    return np.concatenate(mus, axis=0)


def fit_class_gaussians_10pct(
    mu_10pct: np.ndarray,
    labels_10pct: np.ndarray,
    num_classes: int = 10,
    cov_type: str = "ledoit_wolf",
    jitter: float = 1e-6,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Fit one multivariate Gaussian (mean, Cholesky factor L) per class on 10% mu codes ONLY.

    Args:
        mu_10pct: (N, d) posterior means from the labelled 10% subset ONLY.
        labels_10pct: (N,) integer class labels from the labelled 10% subset ONLY.
        num_classes: number of classes (default 10).
        cov_type: "ledoit_wolf" (recommended for n_c < d) or "diagonal".
        jitter: diagonal ridge added before Cholesky factorization for strict PD stability.

    Returns:
        Dict mapping class id c -> (mean_c (d,), chol_c (d, d)) in float64.
    """
    mu_10pct = np.asarray(mu_10pct, dtype=np.float64)
    labels_10pct = np.asarray(labels_10pct, dtype=np.int64)
    if mu_10pct.ndim != 2:
        raise ValueError(f"Expected 2D mu array (N, d), got shape {mu_10pct.shape}")
    if len(mu_10pct) != len(labels_10pct):
        raise ValueError(
            f"Length mismatch: len(mu_10pct)={len(mu_10pct)} vs len(labels_10pct)={len(labels_10pct)}"
        )
    if not np.all(np.isfinite(mu_10pct)):
        raise ValueError("Input mu_10pct contains NaN or Inf values.")
    if cov_type not in ("ledoit_wolf", "diagonal"):
        raise ValueError(f"Unsupported cov_type {cov_type!r}; choose 'ledoit_wolf' or 'diagonal'.")
    if jitter <= 0.0:
        raise ValueError(f"jitter must be positive, got {jitter}")

    d = mu_10pct.shape[1]
    eye = np.eye(d, dtype=np.float64)
    params: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for c in range(num_classes):
        zc = mu_10pct[labels_10pct == c]
        if len(zc) == 0:
            continue
        if len(zc) < 2:
            raise ValueError(
                f"Class {c} has only {len(zc)} sample(s) in the 10% subset; need at least 2 to fit covariance."
            )

        if cov_type == "ledoit_wolf":
            lw = LedoitWolf().fit(zc)
            mean_c = np.asarray(lw.location_, dtype=np.float64)
            cov_c = np.asarray(lw.covariance_, dtype=np.float64)
        else:
            mean_c = zc.mean(axis=0).astype(np.float64)
            var_c = zc.var(axis=0, ddof=1).astype(np.float64)
            cov_c = np.diag(var_c)

        # Symmetrize defensively and add jitter to guarantee strict positive definiteness
        cov_c = 0.5 * (cov_c + cov_c.T) + jitter * eye
        chol_c = np.linalg.cholesky(cov_c)
        if not (np.all(np.isfinite(mean_c)) and np.all(np.isfinite(chol_c))):
            raise ValueError(f"Non-finite Gaussian parameters fitted for class {c}.")
        params[c] = (mean_c, chol_c)

    if not params:
        raise ValueError("No valid classes found in labels_10pct.")
    return params


@torch.no_grad()
def generate_ratio1_samples(
    generator: nn.Module,
    class_gaussians: Dict[int, Tuple[np.ndarray, np.ndarray]],
    real_labels_10pct: np.ndarray,
    device: torch.device | str,
    seed: int = 42,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """Generate exact 1:1 synthetic images per class (matching real_labels_10pct counts).

    Samples z = mu_c + eps @ L_c.T, decodes via generator.decode(z) into [0, 1], and quantizes
    to uint8 NHWC (N, H, W, 3) so synthetic and real images share the exact same transform stack.
    """
    real_labels_10pct = np.asarray(real_labels_10pct, dtype=np.int64)
    torch_device = torch.device(device)
    generator.eval()
    rng = np.random.default_rng(seed)

    syn_img_chunks: List[np.ndarray] = []
    syn_label_chunks: List[np.ndarray] = []
    per_class_counts: Dict[int, int] = {}

    for c in sorted(int(k) for k in class_gaussians.keys()):
        n_c = int((real_labels_10pct == c).sum())
        if n_c == 0:
            continue
        mean_c, chol_c = class_gaussians[c]
        eps = rng.standard_normal((n_c, mean_c.shape[0]))
        z_c = (mean_c[None, :] + eps @ chol_c.T).astype(np.float32)

        decoded_chunks: List[np.ndarray] = []
        for start in range(0, n_c, batch_size):
            z_t = torch.from_numpy(z_c[start : start + batch_size]).to(torch_device)
            imgs_t = generator.decode(z_t).clamp(0.0, 1.0)
            if not torch.all(torch.isfinite(imgs_t)):
                raise ValueError(f"Generator decoded non-finite pixels for class {c}.")
            imgs_np = imgs_t.detach().cpu().numpy().transpose(0, 2, 3, 1)  # (B, H, W, 3)
            imgs_u8 = np.rint(imgs_np * 255.0).clip(0, 255).astype(np.uint8)
            decoded_chunks.append(imgs_u8)

        syn_img_chunks.append(np.concatenate(decoded_chunks, axis=0))
        syn_label_chunks.append(np.full((n_c,), c, dtype=np.int64))
        per_class_counts[c] = n_c

    if not syn_img_chunks:
        raise ValueError("No synthetic samples generated; check real_labels_10pct vs class_gaussians.")

    syn_imgs = np.concatenate(syn_img_chunks, axis=0)
    syn_labels = np.concatenate(syn_label_chunks, axis=0)
    return syn_imgs, syn_labels, per_class_counts


def prepare_ratio1_data_from_npz(
    npz_path: str | Path,
    generator: nn.Module,
    device: torch.device | str,
    cov_type: str = "ledoit_wolf",
    seed: int = 42,
    num_classes: int = 10,
    batch_size: int = 256,
    jitter: float = 1e-6,
) -> Dict[str, Any]:
    """End-to-end strict 10%-only wrapper for Ratio 1 Gaussian fitting and generation.

    This guarantees a single auditable boundary: only train_10pct_indices are ever loaded
    from npz_path before encoding mu, fitting class Gaussians, and decoding synthetic images.
    """
    real_imgs, real_labels, idx_10 = load_10pct_real_subset(npz_path)
    mu_10 = encode_mu_no_aug(generator, real_imgs, device=device, batch_size=batch_size)
    class_gaussians = fit_class_gaussians_10pct(
        mu_10pct=mu_10,
        labels_10pct=real_labels,
        num_classes=num_classes,
        cov_type=cov_type,
        jitter=jitter,
    )
    syn_imgs, syn_labels, per_class_counts = generate_ratio1_samples(
        generator=generator,
        class_gaussians=class_gaussians,
        real_labels_10pct=real_labels,
        device=device,
        seed=seed,
        batch_size=batch_size,
    )
    return {
        "real_imgs": real_imgs,
        "real_labels": real_labels,
        "idx_10": idx_10,
        "mu_10": mu_10,
        "class_gaussians": class_gaussians,
        "syn_imgs": syn_imgs,
        "syn_labels": syn_labels,
        "per_class_counts": per_class_counts,
    }


def build_usefulness_arrays(
    real_imgs: np.ndarray,
    real_labels: np.ndarray,
    ratio: int,
    syn_imgs: Optional[np.ndarray] = None,
    syn_labels: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble training arrays for Ratio 0 (real only) or Ratio 1 (real + 1:1 generated)."""
    if ratio == 0:
        return real_imgs, real_labels
    if ratio == 1:
        if syn_imgs is None or syn_labels is None:
            raise ValueError("syn_imgs and syn_labels must be provided for ratio=1.")
        if len(syn_imgs) != len(real_imgs) or len(syn_labels) != len(real_labels):
            raise ValueError(
                f"Ratio 1 requires 1:1 count: real={len(real_imgs)}, syn={len(syn_imgs)}."
            )
        real_counts = np.bincount(real_labels)
        syn_counts = np.bincount(syn_labels, minlength=len(real_counts))[: len(real_counts)]
        if not np.array_equal(real_counts, syn_counts):
            raise ValueError(
                f"Ratio 1 requires exact per-class 1:1 balance: real={real_counts.tolist()}, "
                f"syn={syn_counts.tolist()}."
            )
        imgs = np.concatenate([real_imgs, syn_imgs], axis=0)
        labels = np.concatenate([real_labels, syn_labels], axis=0)
        return imgs, labels
    raise ValueError(f"Only ratio 0 or 1 is supported in Milestone 2 Step 5, got {ratio!r}.")


# ---------------------------------------------------------------------------
# Optimiser Factory (Matches Step 2's 5 Optimisers + Optional CustomAdamW)
# ---------------------------------------------------------------------------
def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float = 0.0,
    momentum: float = 0.9,
    nesterov: bool = True,
    rmsprop_alpha: float = 0.99,
) -> torch.optim.Optimizer:
    """Instantiate one of the Milestone 2 Step 2 optimisers cleanly."""
    key = optimizer_name.strip().lower().replace("-", "_")
    params = model.parameters()

    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if key == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay)
    if key == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=rmsprop_alpha, weight_decay=weight_decay)
    if key in ("sgd", "sgd_nesterov"):
        use_nesterov = True if key == "sgd_nesterov" else bool(nesterov)
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=use_nesterov,
            weight_decay=weight_decay,
        )
    if key == "custom_adamw":
        mod = importlib.import_module("src.optim.custom_adamw")
        cls = getattr(mod, "CustomAdamW")
        return cls(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(
        f"Unsupported optimizer_name {optimizer_name!r}; expected one of "
        "adamw, adam, nadam, rmsprop, sgd_nesterov, sgd, custom_adamw."
    )


def _register_checkpoint_safe(
    ckpt_mgr: CheckpointManager,
    run_id: str,
    model_type: str,
    ckpt_path: Path,
    notes: str,
) -> str:
    """Preserve repo's 3-column checkpoints.csv header if present."""
    csv_path = ckpt_mgr.checkpoints_csv
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if "filename" not in header and header == ["run_id", "checkpoint", "sha256"]:
            sha256 = compute_sha256(ckpt_path)
            rows: List[Dict[str, str]] = []
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                raw_lines = f.read().splitlines()
            # Preserve any existing rows verbatim except replacing matching run_id
            kept_lines = [raw_lines[0]] if raw_lines else ["run_id,checkpoint,sha256"]
            for line in raw_lines[1:]:
                if line.startswith(f"{run_id},"):
                    continue
                kept_lines.append(line)
            try:
                rel_ckpt = ckpt_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            except Exception:
                rel_ckpt = ckpt_path.as_posix()
            kept_lines.append(f"{run_id},{rel_ckpt},{sha256}")
            with open(csv_path, "w", newline="\n", encoding="utf-8") as f:
                f.write("\n".join(kept_lines) + "\n")
            return sha256

    return ckpt_mgr.register(
        run_id=run_id,
        model_type=model_type,
        ckpt_path=ckpt_path,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Training & Single-Use TEST Evaluation
# ---------------------------------------------------------------------------
def train_usefulness_run(
    run_id: str,
    ratio: int,
    seed: int = 42,
    arch: str = "small_resnet",
    dropout: float = 0.2,
    optimizer_name: str = "adamw",
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    momentum: float = 0.9,
    nesterov: bool = True,
    warmup_steps: int = 150,
    use_cosine: bool = True,
    grad_clip_norm: float = 1.0,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    generator_ckpt: Optional[str | Path] = None,
    generator_name: Optional[str] = None,
    generator_selection_reason: str = "",
    cov_type: str = "ledoit_wolf",
    normalize: bool = True,
    max_steps: Optional[int] = None,
    eval_every_steps: Optional[int] = None,
    patience: Optional[int] = None,
    batch_size: Optional[int] = None,
    gen_batch_size: int = 256,
    ckpt_dir: str | Path = "checkpoints",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    device: Optional[str] = None,
    num_workers: int = 0,
    member: str = "Ali Mahmoud El-Desouky (Habib)",
    verbose: bool = True,
    _precomputed_ratio1: Optional[Dict[str, Any]] = None,
    _generator_override: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Train one Milestone 2 Step 5 run (Ratio 0 or Ratio 1) at 10% labels.

    Never reads test_images/test_labels from dataset_64x64.npz.
    """
    if ratio not in (0, 1):
        raise ValueError(f"ratio must be 0 or 1, got {ratio!r}")

    canonical_arch = canonical_arch_name(arch)
    if isinstance(config_path, dict):
        cfg = copy.deepcopy(config_path)
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    npz_path = Path(cfg["data"]["dataset_npz_path"])
    stats_path = Path(cfg["data"]["stats_path"])
    image_size = int(cfg["data"]["image_size"])
    clf_cfg = cfg.get("classifier", {})
    num_classes = int(clf_cfg.get("num_classes", 10))
    batch_size = int(batch_size if batch_size is not None else clf_cfg.get("batch_size", 128))
    max_steps = int(max_steps if max_steps is not None else clf_cfg.get("max_steps", 3000))
    eval_every_steps = int(
        eval_every_steps if eval_every_steps is not None else clf_cfg.get("eval_every_steps", 100)
    )
    patience = int(patience if patience is not None else clf_cfg.get("early_stop_patience", 5))

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(seed, torch_device)

    # Strictly load 10% labelled subset + VAL only (zero 90% label & zero TEST access)
    gen_sha256: Optional[str] = None
    per_class_generated: Dict[int, int] = {}
    n_generated = 0
    syn_imgs: Optional[np.ndarray] = None
    syn_labels: Optional[np.ndarray] = None

    if ratio == 0:
        real_imgs, real_labels, _idx_10 = load_10pct_real_subset(npz_path)
    else:
        if _precomputed_ratio1 is not None:
            real_imgs = _precomputed_ratio1["real_imgs"]
            real_labels = _precomputed_ratio1["real_labels"]
            syn_imgs = _precomputed_ratio1["syn_imgs"]
            syn_labels = _precomputed_ratio1["syn_labels"]
            per_class_generated = {int(k): int(v) for k, v in _precomputed_ratio1["per_class_counts"].items()}
            gen_sha256 = _precomputed_ratio1.get("generator_sha256")
        else:
            if _generator_override is not None:
                generator = _generator_override.to(torch_device)
            elif generator_ckpt is not None:
                ckpt_p = Path(generator_ckpt)
                gen_sha256 = compute_sha256(ckpt_p)
                generator, _latent_dim, _beta = load_m1_vae(ckpt_p, str(torch_device))
            else:
                raise ValueError("Ratio 1 requires --generator-ckpt (or _generator_override / _precomputed_ratio1).")

            prep = prepare_ratio1_data_from_npz(
                npz_path=npz_path,
                generator=generator,
                device=torch_device,
                cov_type=cov_type,
                seed=seed,
                num_classes=num_classes,
                batch_size=gen_batch_size,
            )
            real_imgs = prep["real_imgs"]
            real_labels = prep["real_labels"]
            syn_imgs = prep["syn_imgs"]
            syn_labels = prep["syn_labels"]
            per_class_generated = {int(k): int(v) for k, v in prep["per_class_counts"].items()}
        n_generated = int(len(syn_imgs))

    train_imgs, train_labels = build_usefulness_arrays(
        real_imgs=real_imgs,
        real_labels=real_labels,
        ratio=ratio,
        syn_imgs=syn_imgs,
        syn_labels=syn_labels,
    )
    val_imgs, val_labels = load_val_split(npz_path)

    mean, std = load_norm_stats(stats_path) if normalize else (None, None)
    train_tf = build_transforms(image_size, augment=True, normalize=normalize, mean=mean, std=std)
    eval_tf = build_transforms(image_size, augment=False, normalize=normalize, mean=mean, std=std)

    train_ds = ImageNetSubsetDataset(train_imgs, train_labels, transform=train_tf)
    val_ds = ImageNetSubsetDataset(val_imgs, val_labels, transform=eval_tf)

    loader_gen = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    # Re-seed immediately before model initialization so Ratio 0 & Ratio 1 start from IDENTICAL weights
    set_seed(seed, torch_device)
    model_ctor_kwargs: Dict[str, Any] = {"num_classes": num_classes, "dropout": dropout}
    model = build_m2_classifier(canonical_arch, **model_ctor_kwargs).to(torch_device)
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    optimizer = build_optimizer(
        model,
        optimizer_name=optimizer_name,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
    )
    scheduler = (
        build_warmup_cosine_scheduler(optimizer, max_steps=max_steps, warmup_steps=warmup_steps)
        if use_cosine
        else None
    )

    run_config: Dict[str, Any] = {
        "milestone": 2,
        "step": "step5_usefulness",
        "ratio": ratio,
        "label_fraction": 0.1,
        "zero_label_leakage_10pct_only": True,
        "arch": canonical_arch,
        "model_kwargs": {"arch": canonical_arch, **model_ctor_kwargs},
        "pretrained": False,
        "normalize": normalize,
        "norm_stats_path": str(stats_path) if normalize else None,
        "augment_train": True,
        "optimizer": optimizer_name,
        "lr": lr,
        "weight_decay": weight_decay,
        "momentum": momentum if "sgd" in optimizer_name.lower() else None,
        "nesterov": nesterov if "sgd" in optimizer_name.lower() else None,
        "dropout": dropout,
        "scheduler": "warmup_cosine" if use_cosine else "constant",
        "warmup_steps": warmup_steps if use_cosine else 0,
        "grad_clip_norm": grad_clip_norm,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "early_stop_patience": patience,
        "seed": seed,
        "n_real": int(len(real_imgs)),
        "n_generated": n_generated,
        "n_train_total": int(len(train_ds)),
        "n_val": int(len(val_ds)),
        "generator_name": generator_name if ratio == 1 else None,
        "generator_ckpt": str(generator_ckpt) if (ratio == 1 and generator_ckpt is not None) else None,
        "generator_sha256": gen_sha256 if ratio == 1 else None,
        "generator_selection_reason": generator_selection_reason if ratio == 1 else "",
        "cov_type": cov_type if ratio == 1 else None,
        "per_class_generated": per_class_generated if ratio == 1 else {},
        "trainable_params": trainable_params,
        "total_params": total_params,
    }

    run_logger = RunLogger(
        run_id=run_id,
        member=member,
        config=run_config,
        seed=seed,
        runs_dir=str(runs_dir),
    )
    ckpt_mgr = CheckpointManager(checkpoints_csv=str(checkpoints_csv))

    step = 0
    epochs_completed = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_step = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve_evals = 0
    early_stopped = False

    running_loss = 0.0
    running_samples = 0
    train_iter = iter(train_loader)

    try:
        while step < max_steps:
            try:
                batch_x, batch_y = next(train_iter)
            except StopIteration:
                epochs_completed += 1
                train_iter = iter(train_loader)
                batch_x, batch_y = next(train_iter)

            batch_x = batch_x.to(torch_device, non_blocking=True)
            batch_y = batch_y.to(torch_device, non_blocking=True)

            model.train()
            logits = model(batch_x)
            loss = F.cross_entropy(logits, batch_y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            step += 1
            running_loss += float(loss.item()) * int(batch_y.size(0))
            running_samples += int(batch_y.size(0))

            if (step % eval_every_steps == 0) or (step == max_steps):
                train_loss = running_loss / max(running_samples, 1)
                running_loss = 0.0
                running_samples = 0

                val_metrics = evaluate_loader(model, val_loader, torch_device)
                val_f1 = val_metrics["macro_f1"]
                val_acc = val_metrics["acc"]
                val_loss = val_metrics["loss"]
                cur_lr = float(optimizer.param_groups[0]["lr"])

                run_logger.log_step(
                    {
                        "step": step,
                        "lr": round(cur_lr, 8),
                        "train_loss": round(train_loss, 6),
                        "val_loss": round(val_loss, 6),
                        "val_acc": round(val_acc, 4),
                        "val_macro_f1": round(val_f1, 4),
                    }
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    best_step = step
                    no_improve_evals = 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    no_improve_evals += 1

                if verbose:
                    print(
                        f"[{run_id}] step {step:4d}/{max_steps} | lr={cur_lr:.2e} | "
                        f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                        f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | best_f1={best_val_f1:.4f}"
                    )

                if patience > 0 and no_improve_evals >= patience:
                    early_stopped = True
                    if verbose:
                        print(f"[{run_id}] Early stopping at step {step} (patience={patience}).")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        best_ckpt_path = Path(ckpt_dir) / run_id / "best_ckpt.pt"
        ckpt_sha256 = ckpt_mgr.save(
            path=best_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epochs_completed,
            global_step=best_step,
            best_val_metric=best_val_f1,
            model_type="m2_step5_classifier",
            model_kwargs={"arch": canonical_arch, **model_ctor_kwargs},
            extra={
                "milestone": 2,
                "step": "step5_usefulness",
                "ratio": ratio,
                "seed": seed,
                "arch": canonical_arch,
                "optimizer": optimizer_name,
                "lr": lr,
                "weight_decay": weight_decay,
                "normalize": normalize,
                "norm_stats_path": str(stats_path) if normalize else None,
                "generator_name": generator_name if ratio == 1 else None,
                "generator_sha256": gen_sha256 if ratio == 1 else None,
                "cov_type": cov_type if ratio == 1 else None,
                "zero_label_leakage_10pct_only": True,
            },
        )
        _register_checkpoint_safe(
            ckpt_mgr=ckpt_mgr,
            run_id=run_id,
            model_type="m2_step5_classifier",
            ckpt_path=best_ckpt_path,
            notes=f"ratio={ratio}, seed={seed}, best_val_macro_f1={best_val_f1:.4f}",
        )

        final_metrics = {
            "best_step": best_step,
            "steps_executed": step,
            "epochs_completed": epochs_completed,
            "early_stopped": early_stopped,
            "best_val_macro_f1": round(best_val_f1, 4),
            "best_val_acc": round(best_val_acc, 4),
            "best_val_loss": round(best_val_loss, 6),
            "trainable_params": trainable_params,
            "total_params": total_params,
            "best_checkpoint": str(best_ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
        }
        run_logger.finish(final_metrics, status="completed")
        return {
            "run_id": run_id,
            "record": run_logger.record,
            "final_metrics": final_metrics,
            "best_ckpt_path": best_ckpt_path,
        }
    except Exception:
        run_logger.finish({"steps_executed": step}, status="failed")
        raise


@torch.no_grad()
def eval_usefulness_run_on_test(
    run_id: str,
    ckpt_path: str | Path,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    runs_dir: str | Path = "results/runs",
    batch_size: int = 128,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Run ONE final TEST evaluation for a finalized Step 5 checkpoint and update its JSON."""
    if isinstance(config_path, dict):
        cfg = copy.deepcopy(config_path)
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_path = Path(ckpt_path)
    model, ckpt = load_m2_checkpoint(ckpt_path, device=torch_device)
    normalize = bool(ckpt.get("extra", {}).get("normalize", True))

    npz_path = Path(cfg["data"]["dataset_npz_path"])
    stats_path = Path(cfg["data"]["stats_path"])
    image_size = int(cfg["data"]["image_size"])
    mean, std = load_norm_stats(stats_path) if normalize else (None, None)
    test_tf = build_transforms(image_size, augment=False, normalize=normalize, mean=mean, std=std)

    test_imgs, test_lbls = load_test_split(npz_path)
    test_loader = DataLoader(
        ImageNetSubsetDataset(test_imgs, test_lbls, transform=test_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    metrics = evaluate_loader(model, test_loader, torch_device)

    run_json = Path(runs_dir) / f"{run_id}.json"
    if run_json.is_file():
        record = json.loads(run_json.read_text(encoding="utf-8"))
        fm = record.setdefault("final_metrics", {})
        fm["test_acc"] = round(float(metrics["acc"]), 4)
        fm["test_macro_f1"] = round(float(metrics["macro_f1"]), 4)
        fm["test_loss"] = round(float(metrics["loss"]), 6)
        fm["inference_ms_per_img"] = float(metrics["inference_ms_per_img"])
        tmp_path = run_json.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp_path, run_json)

    print(
        f"[TEST ONCE] {run_id}: acc={metrics['acc']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, inf_ms={metrics['inference_ms_per_img']:.4f}"
    )
    return {
        "test_acc": float(metrics["acc"]),
        "test_macro_f1": float(metrics["macro_f1"]),
        "test_loss": float(metrics["loss"]),
        "inference_ms_per_img": float(metrics["inference_ms_per_img"]),
    }


def run_usefulness_suite(
    ratios: Sequence[int] = DEFAULT_RATIOS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    run_prefix: str = "m2_s5",
    eval_test_after: bool = False,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Run the controlled Step 5 suite (default: Ratios [0, 1] x Seeds [42, 123, 456] = 6 runs)."""
    results: List[Dict[str, Any]] = []
    for ratio in ratios:
        for seed in seeds:
            run_id = f"{run_prefix}_r{ratio}_s{seed}"
            res = train_usefulness_run(run_id=run_id, ratio=ratio, seed=seed, **kwargs)
            if eval_test_after:
                test_res = eval_usefulness_run_on_test(
                    run_id=run_id,
                    ckpt_path=res["best_ckpt_path"],
                    config_path=kwargs.get("config_path", "configs/base.yaml"),
                    data_path=kwargs.get("data_path"),
                    runs_dir=kwargs.get("runs_dir", "results/runs"),
                    batch_size=kwargs.get("batch_size") or 128,
                    device=kwargs.get("device"),
                )
                res["test_metrics"] = test_res
            results.append(res)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Milestone 2 Step 5: Usefulness of generated images at 10% labels (zero label leakage)."
    )
    p.add_argument("--run-suite", action="store_true", help="Run ratios x seeds grid (default 6 runs).")
    p.add_argument("--eval-test", action="store_true", help="Run one-time TEST evaluation for --run-id.")
    p.add_argument("--eval-test-after", action="store_true", help="Evaluate TEST once after each run in --run-suite.")
    p.add_argument("--run-id", type=str, default=None, help="Single run ID (required unless --run-suite).")
    p.add_argument("--run-prefix", type=str, default="m2_s5")
    p.add_argument("--ratio", type=int, choices=[0, 1], default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=int, nargs="+", default=list(DEFAULT_RATIOS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--arch", type=str, choices=list(ARCH_REGISTRY.keys()), default="small_resnet")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        help="Winner from Step 2 (adamw, adam, nadam, rmsprop, sgd_nesterov, custom_adamw).",
    )
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--no-nesterov", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--no-cosine", action="store_true")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    p.add_argument("--data", type=Path, default=None)
    p.add_argument(
        "--generator-ckpt",
        type=Path,
        default=None,
        help="Path to the lower-FID generator checkpoint from Table 2.3 (required for Ratio 1).",
    )
    p.add_argument("--generator-name", type=str, default=None)
    p.add_argument("--generator-selection-reason", type=str, default="")
    p.add_argument("--cov-type", type=str, choices=["ledoit_wolf", "diagonal"], default="ledoit_wolf")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--eval-every-steps", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--gen-batch-size", type=int, default=256)
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--member", type=str, default="Ali Mahmoud El-Desouky (Habib)")
    p.add_argument("--quiet", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.eval_test:
        if not args.run_id:
            raise ValueError("--run-id is required with --eval-test.")
        ckpt_path = args.ckpt or (args.ckpt_dir / args.run_id / "best_ckpt.pt")
        eval_usefulness_run_on_test(
            run_id=args.run_id,
            ckpt_path=ckpt_path,
            config_path=args.config,
            data_path=args.data,
            runs_dir=args.runs_dir,
            batch_size=args.batch_size or 128,
            device=args.device,
        )
        return

    common_kwargs: Dict[str, Any] = {
        "arch": args.arch,
        "dropout": args.dropout,
        "optimizer_name": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "momentum": args.momentum,
        "nesterov": not args.no_nesterov,
        "warmup_steps": args.warmup_steps,
        "use_cosine": not args.no_cosine,
        "grad_clip_norm": args.grad_clip_norm,
        "config_path": args.config,
        "data_path": args.data,
        "generator_ckpt": args.generator_ckpt,
        "generator_name": args.generator_name,
        "generator_selection_reason": args.generator_selection_reason,
        "cov_type": args.cov_type,
        "normalize": not args.no_normalize,
        "max_steps": args.max_steps,
        "eval_every_steps": args.eval_every_steps,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "gen_batch_size": args.gen_batch_size,
        "ckpt_dir": args.ckpt_dir,
        "runs_dir": args.runs_dir,
        "checkpoints_csv": args.checkpoints_csv,
        "device": args.device,
        "num_workers": args.num_workers,
        "member": args.member,
        "verbose": not args.quiet,
    }

    if args.run_suite:
        run_usefulness_suite(
            ratios=args.ratios,
            seeds=args.seeds,
            run_prefix=args.run_prefix,
            eval_test_after=args.eval_test_after,
            **common_kwargs,
        )
        return

    if not args.run_id:
        raise ValueError("--run-id is required for single-run mode (or pass --run-suite).")
    train_usefulness_run(run_id=args.run_id, ratio=args.ratio, seed=args.seed, **common_kwargs)


if __name__ == "__main__":
    main()
