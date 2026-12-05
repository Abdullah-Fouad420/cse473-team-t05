"""Supervised Baseline trainer (Classifier 3) for CSE473 Milestone 1, Step 4B (Team T05 — Habib).

Scientific Role & Parity Contract:
  * Uses the EXACT same ConvEncoder(latent_dim=128, channels=(32, 64, 128)) and
    LinearProbe(128, 10) classification head as Amr's Classifier 2 (Fine-Tuned AE),
    ensuring zero architectural confounders.
  * Initialized from scratch with random weights (Kaiming init by default; never loads AE weights).
  * Enforces identical fair-comparison protocol:
      - Inputs in [0, 1] (normalize=False)
      - Shared TRAIN augmentations: RandomCrop(64, padding=4, reflect) + RandomHorizontalFlip(0.5)
      - Step-based training budget (max_steps=3000, eval_every_steps=100, early_stop_patience=5 on VAL Macro-F1)
  * Zero TEST leakage during training/tuning: TEST is only loaded under explicit --eval-test.
  * Supports Colab auto-resume from last_ckpt.pt and accumulates session time in results/runs/<run_id>.json.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data.dataset import ImageNetSubsetDataset, build_transforms
from src.models.autoencoder import ConvEncoder, count_trainable_params
from src.models.classifiers import EncoderClassifier, LinearProbe, MLPProbe
from src.utils.tracking import CheckpointManager, RunLogger, compute_sha256


def set_seed(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def apply_weight_init(model: nn.Module, init_method: str = "kaiming_normal") -> None:
    """Initialize Conv2d/Linear/BatchNorm layers explicitly.

    Kaiming init compensates for ReLU/LeakyReLU zeroing negative activations;
    'pytorch_default' leaves PyTorch's built-in Kaiming uniform init untouched;
    'xavier_uniform' is provided for controlled initialization ablations.
    """
    if init_method == "pytorch_default":
        return

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            if init_method == "kaiming_normal":
                nn.init.kaiming_normal_(module.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
            elif init_method == "kaiming_uniform":
                nn.init.kaiming_uniform_(module.weight, a=0.2, mode="fan_in", nonlinearity="leaky_relu")
            elif init_method == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight)
            else:
                raise ValueError(f"Unsupported init_method: {init_method!r}")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            if init_method == "kaiming_normal":
                nn.init.kaiming_normal_(module.weight, a=0.0, mode="fan_in", nonlinearity="linear")
            elif init_method == "kaiming_uniform":
                nn.init.kaiming_uniform_(module.weight, a=0.0, mode="fan_in", nonlinearity="linear")
            elif init_method == "xavier_uniform":
                nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


def build_supervised_classifier(
    latent_dim: int = 128,
    channels: Tuple[int, ...] = (32, 64, 128),
    head_type: str = "linear",
    hidden_dim: int = 128,
    num_classes: int = 10,
    init_method: str = "kaiming_normal",
) -> EncoderClassifier:
    """Build freshly initialized Classifier 3 matching Classifier 2's architecture."""
    encoder = ConvEncoder(latent_dim=latent_dim, channels=tuple(channels))
    if head_type == "linear":
        head: nn.Module = LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
    elif head_type == "mlp":
        head = MLPProbe(latent_dim=latent_dim, hidden_dim=hidden_dim, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported head_type: {head_type!r}")
    model = EncoderClassifier(encoder, head)
    apply_weight_init(model, init_method=init_method)
    return model


def load_npz_train_val(
    cfg: Dict[str, Any],
    label_fraction: float,
    batch_size: int,
    augment_train: bool,
    seed: int,
    num_workers: int = 0,
    normalize: bool = False,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Load strictly TRAIN and VAL splits from dataset_64x64.npz (never reads TEST)."""
    npz_path = Path(cfg["data"]["dataset_npz_path"])
    image_size = int(cfg["data"]["image_size"])

    with np.load(npz_path, allow_pickle=False) as data:
        train_imgs = data["train_images"]
        train_lbls = data["train_labels"]

        if abs(label_fraction - 0.1) < 1e-6:
            idx_10 = data["train_10pct_indices"]
            train_imgs = train_imgs[idx_10]
            train_lbls = train_lbls[idx_10]
        elif abs(label_fraction - 1.0) > 1e-6:
            raise ValueError(f"Only label_fraction 1.0 or 0.1 is supported, got {label_fraction}")

        val_imgs = data["val_images"]
        val_lbls = data["val_labels"]

    mean = std = None
    if normalize:
        stats_path = Path(cfg["data"]["stats_path"])
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]

    train_tf = build_transforms(image_size, augment=augment_train, normalize=normalize, mean=mean, std=std)
    eval_tf = build_transforms(image_size, augment=False, normalize=normalize, mean=mean, std=std)

    train_ds = ImageNetSubsetDataset(train_imgs, train_lbls, transform=train_tf)
    val_ds = ImageNetSubsetDataset(val_imgs, val_lbls, transform=eval_tf)

    generator = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


def load_npz_test(
    cfg: Dict[str, Any],
    batch_size: int = 128,
    num_workers: int = 0,
    normalize: bool = False,
) -> DataLoader:
    """Load TEST split ONLY for the single final evaluation of finalized models."""
    npz_path = Path(cfg["data"]["dataset_npz_path"])
    image_size = int(cfg["data"]["image_size"])
    with np.load(npz_path, allow_pickle=False) as data:
        test_imgs = data["test_images"]
        test_lbls = data["test_labels"]

    mean = std = None
    if normalize:
        stats_path = Path(cfg["data"]["stats_path"])
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]

    test_tf = build_transforms(image_size, augment=False, normalize=normalize, mean=mean, std=std)
    test_ds = ImageNetSubsetDataset(test_imgs, test_lbls, transform=test_tf)
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    preprocess_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """Compute cross-entropy loss, Top-1 accuracy, and Macro-F1 on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        if preprocess_fn is not None:
            x = preprocess_fn(x)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits, y_dev, reduction="sum")

        total_loss += float(loss.item())
        total_samples += int(y.size(0))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "num_samples": int(total_samples),
    }


@torch.no_grad()
def measure_inference_ms_per_img(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    min_batches: int = 100,
    warmup_batches: int = 5,
    preprocess_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_amp: bool = False,
) -> float:
    """Measure synchronized GPU/CPU inference latency (ms/image) over 100+ batches."""
    model.eval()
    batches = list(loader)
    if not batches:
        return 0.0

    # Warm up CUDA kernels / allocator before timing
    for i in range(warmup_batches):
        bx, _ = batches[i % len(batches)]
        bx = bx.to(device, non_blocking=True)
        if preprocess_fn is not None:
            bx = preprocess_fn(bx)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            _ = model(bx)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    total_imgs = 0
    for i in range(min_batches):
        bx, _ = batches[i % len(batches)]
        bx = bx.to(device, non_blocking=True)
        if preprocess_fn is not None:
            bx = preprocess_fn(bx)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            _ = model(bx)
        total_imgs += int(bx.size(0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / max(total_imgs, 1), 4)


def retry_win_io(fn: Callable[..., Any], *args: Any, retries: int = 8, **kwargs: Any) -> Any:
    """Retry transient Windows PermissionError (WinError 32) on atomic file replaces."""
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def register_checkpoint_safe(
    ckpt_mgr: CheckpointManager,
    run_id: str,
    model_type: str,
    ckpt_path: Path,
    notes: str,
) -> str:
    """Register checkpoint SHA-256 while preserving existing CSV schema."""
    csv_path = ckpt_mgr.checkpoints_csv
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if "filename" not in header and header == ["run_id", "checkpoint", "sha256"]:
            sha256 = compute_sha256(ckpt_path)
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["run_id"] != run_id]
            rows.append({"run_id": run_id, "checkpoint": str(ckpt_path), "sha256": sha256})
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["run_id", "checkpoint", "sha256"])
                writer.writeheader()
                writer.writerows(rows)
            return sha256

    return ckpt_mgr.register(
        run_id=run_id,
        model_type=model_type,
        ckpt_path=ckpt_path,
        notes=notes,
    )


def update_run_json_test_metrics(
    run_json_path: Path,
    test_acc: float,
    test_macro_f1: float,
    inference_ms_per_img: float,
) -> None:
    """Attach final TEST metrics to an existing results/runs/<run_id>.json atomically."""
    if not run_json_path.is_file():
        raise FileNotFoundError(f"Run JSON not found: {run_json_path}")
    with open(run_json_path, "r", encoding="utf-8") as f:
        record = json.load(f)

    fm = record.setdefault("final_metrics", {})
    fm["test_acc"] = round(float(test_acc), 4)
    fm["test_macro_f1"] = round(float(test_macro_f1), 4)
    fm["inference_ms_per_img"] = round(float(inference_ms_per_img), 4)

    tmp_path = run_json_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    retry_win_io(os.replace, tmp_path, run_json_path)


def train_supervised_baseline(
    run_id: str,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    label_fraction: float = 1.0,
    seed: int = 42,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    latent_dim: int = 128,
    channels: Tuple[int, ...] = (32, 64, 128),
    head_type: str = "linear",
    hidden_dim: int = 128,
    init_method: str = "kaiming_normal",
    max_steps: Optional[int] = None,
    eval_every_steps: Optional[int] = None,
    patience: Optional[int] = None,
    batch_size: Optional[int] = None,
    ckpt_dir: str | Path = "checkpoints",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    device: Optional[str] = None,
    num_workers: int = 0,
    resume: bool = True,
    member: str = "Habib",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train Classifier 3 (Supervised Baseline) from random initialization."""
    if isinstance(config_path, dict):
        cfg = copy.deepcopy(config_path)
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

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

    model = build_supervised_classifier(
        latent_dim=latent_dim,
        channels=channels,
        head_type=head_type,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        init_method=init_method,
    ).to(torch_device)

    train_loader, val_loader, n_train, n_val = load_npz_train_val(
        cfg=cfg,
        label_fraction=label_fraction,
        batch_size=batch_size,
        augment_train=True,
        seed=seed,
        num_workers=num_workers,
        normalize=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    trainable_params = count_trainable_params(model)
    total_params = sum(p.numel() for p in model.parameters())

    run_config = {
        "mode": "supervised_baseline",
        "head_type": head_type,
        "init_method": init_method,
        "ae_ckpt": None,
        "latent_dim": latent_dim,
        "channels": list(channels),
        "num_classes": num_classes,
        "hidden_dim": hidden_dim if head_type == "mlp" else None,
        "dropout": 0.0,
        "label_fraction": label_fraction,
        "normalize": False,
        "augment_train": True,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "early_stop_patience": patience,
        "lr": lr,
        "encoder_lr_mult": 1.0,
        "weight_decay": weight_decay,
        "seed": seed,
        "n_train": n_train,
        "n_val": n_val,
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

    run_ckpt_dir = Path(ckpt_dir) / run_id
    last_ckpt_path = run_ckpt_dir / "last_ckpt.pt"
    best_ckpt_path = run_ckpt_dir / "best_ckpt.pt"

    model_kwargs: Dict[str, Any] = {
        "latent_dim": latent_dim,
        "head_type": head_type,
        "num_classes": num_classes,
    }
    if head_type == "mlp":
        model_kwargs["hidden_dim"] = hidden_dim

    step = 0
    epochs_completed = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_step = 0
    no_improve_evals = 0
    early_stopped = False
    running_loss = 0.0
    running_samples = 0

    if resume and last_ckpt_path.is_file():
        ckpt = ckpt_mgr.load(last_ckpt_path, model=model, optimizer=optimizer, device=str(torch_device))
        extra = ckpt.get("extra", {})
        step = int(ckpt.get("global_step", 0))
        epochs_completed = int(ckpt.get("epoch", 0))
        best_val_f1 = float(extra.get("best_val_f1", -1.0))
        best_val_acc = float(extra.get("best_val_acc", 0.0))
        best_val_loss = float(extra.get("best_val_loss", float("inf")))
        best_step = int(extra.get("best_step", 0))
        no_improve_evals = int(extra.get("no_improve_evals", 0))
        early_stopped = bool(extra.get("early_stopped", False))
        running_loss = float(extra.get("running_loss", 0.0))
        running_samples = int(extra.get("running_samples", 0))
        if verbose:
            print(f"[{run_id}] Resumed from {last_ckpt_path} at step {step} (best_val_f1={best_val_f1:.4f})")

    train_iter = iter(train_loader)
    eval_count = 0
    try:
        while step < max_steps and not early_stopped:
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
            optimizer.step()

            step += 1
            running_loss += float(loss.item()) * int(batch_y.size(0))
            running_samples += int(batch_y.size(0))

            if (step % eval_every_steps == 0) or (step == max_steps):
                eval_count += 1
                train_loss = running_loss / max(running_samples, 1)
                running_loss = 0.0
                running_samples = 0

                val_metrics = evaluate_classifier(model, val_loader, torch_device)
                val_f1 = val_metrics["macro_f1"]
                val_acc = val_metrics["acc"]
                val_loss = val_metrics["loss"]

                retry_win_io(
                    run_logger.log_step,
                    {
                        "step": step,
                        "train_loss": round(train_loss, 6),
                        "val_loss": round(val_loss, 6),
                        "val_acc": round(val_acc, 4),
                        "val_macro_f1": round(val_f1, 4),
                    },
                )

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_val_loss = val_loss
                    best_step = step
                    no_improve_evals = 0
                    retry_win_io(
                        ckpt_mgr.save,
                        path=best_ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        epoch=epochs_completed,
                        global_step=best_step,
                        best_val_metric=best_val_f1,
                        model_type="encoder_classifier",
                        model_kwargs=model_kwargs,
                        extra={
                            "mode": "supervised_baseline",
                            "init_method": init_method,
                            "label_fraction": label_fraction,
                            "seed": seed,
                            "normalize": False,
                        },
                    )
                else:
                    no_improve_evals += 1

                if verbose:
                    print(
                        f"[{run_id}] step {step}/{max_steps} | "
                        f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                        f"val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | best_f1={best_val_f1:.4f}"
                    )

                if patience > 0 and no_improve_evals >= patience:
                    early_stopped = True
                    if verbose:
                        print(f"[{run_id}] Early stopping at step {step}.")

                if (eval_count % 5 == 0) or early_stopped or (step == max_steps):
                    retry_win_io(
                        ckpt_mgr.save,
                        path=last_ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        epoch=epochs_completed,
                        global_step=step,
                        best_val_metric=best_val_f1,
                        model_type="encoder_classifier",
                        model_kwargs=model_kwargs,
                        extra={
                            "best_val_f1": best_val_f1,
                            "best_val_acc": best_val_acc,
                            "best_val_loss": best_val_loss,
                            "best_step": best_step,
                            "no_improve_evals": no_improve_evals,
                            "early_stopped": early_stopped,
                            "running_loss": running_loss,
                            "running_samples": running_samples,
                        },
                    )

        if best_ckpt_path.is_file():
            ckpt_mgr.load(best_ckpt_path, model=model, device=str(torch_device))
        model.eval()
        inf_ms = measure_inference_ms_per_img(model, val_loader, torch_device, min_batches=100)
        ckpt_sha256 = retry_win_io(
            register_checkpoint_safe,
            ckpt_mgr=ckpt_mgr,
            run_id=run_id,
            model_type="encoder_classifier",
            ckpt_path=best_ckpt_path,
            notes=f"mode=supervised_baseline, label_fraction={label_fraction}, best_val_macro_f1={best_val_f1:.4f}",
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
            "inference_ms_per_img": inf_ms,
            "best_checkpoint": str(best_ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
        }
        retry_win_io(run_logger.finish, final_metrics, status="completed")
        return {
            "run_id": run_id,
            "final_metrics": final_metrics,
            "best_ckpt_path": best_ckpt_path,
        }
    except Exception:
        retry_win_io(run_logger.finish, {"steps_executed": step}, status="failed")
        raise


def eval_supervised_on_test(
    run_id: str,
    ckpt_path: Path,
    config_path: Path = Path("configs/base.yaml"),
    data_path: Optional[Path] = None,
    runs_dir: Path = Path("results/runs"),
    batch_size: int = 128,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Run ONE final TEST evaluation for a finalized Classifier 3 checkpoint."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    kwargs = ckpt.get("model_kwargs", {})
    model = build_supervised_classifier(
        latent_dim=int(kwargs.get("latent_dim", 128)),
        head_type=str(kwargs.get("head_type", "linear")),
        hidden_dim=int(kwargs.get("hidden_dim", 128)),
        num_classes=int(kwargs.get("num_classes", 10)),
        init_method="pytorch_default",
    ).to(torch_device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loader = load_npz_test(cfg, batch_size=batch_size, normalize=False)
    metrics = evaluate_classifier(model, test_loader, torch_device)
    inf_ms = measure_inference_ms_per_img(model, test_loader, torch_device, min_batches=100)

    run_json = Path(runs_dir) / f"{run_id}.json"
    if run_json.is_file():
        update_run_json_test_metrics(run_json, metrics["acc"], metrics["macro_f1"], inf_ms)

    print(
        f"[TEST] {run_id}: acc={metrics['acc']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, inf_ms={inf_ms:.4f}"
    )
    return {
        "test_acc": metrics["acc"],
        "test_macro_f1": metrics["macro_f1"],
        "inference_ms_per_img": inf_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classifier 3: Supervised Baseline (random init).")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--label-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--head-type", type=str, choices=["linear", "mlp"], default="linear")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument(
        "--init-method",
        type=str,
        choices=["kaiming_normal", "kaiming_uniform", "xavier_uniform", "pytorch_default"],
        default="kaiming_normal",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate finalized best_ckpt.pt ONCE on TEST.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Checkpoint path for --eval-test.")
    parser.add_argument("--member", type=str, default="Habib")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.eval_test:
        ckpt_path = args.ckpt or (args.ckpt_dir / args.run_id / "best_ckpt.pt")
        eval_supervised_on_test(
            run_id=args.run_id,
            ckpt_path=ckpt_path,
            config_path=args.config,
            data_path=args.data,
            runs_dir=args.runs_dir,
            batch_size=args.batch_size or 128,
            device=args.device,
        )
        return

    train_supervised_baseline(
        run_id=args.run_id,
        config_path=args.config,
        data_path=args.data,
        label_fraction=args.label_fraction,
        seed=args.seed,
        lr=args.lr,
        weight_decay=args.weight_decay,
        latent_dim=args.latent_dim,
        head_type=args.head_type,
        hidden_dim=args.hidden_dim,
        init_method=args.init_method,
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience=args.patience,
        batch_size=args.batch_size,
        ckpt_dir=args.ckpt_dir,
        runs_dir=args.runs_dir,
        checkpoints_csv=args.checkpoints_csv,
        device=args.device,
        num_workers=args.num_workers,
        resume=not args.no_resume,
        member=args.member,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
