"""Milestone 2 Step 1: Training & evaluation harness for 3 scratch classifiers (Team T05 — Amr).

Trains SmallResNet, SmallMobileNetV2, or SmallViT from random initialization (zero
pretrained weights) on Team T05's locked 64x64 dataset under Milestone 1's exact protocol:
  * TRAIN-only z-score normalization from configs/norm_stats.json (normalize=True)
  * M1 augmentations: RandomCrop(64, padding=4, padding_mode="reflect") + RandomHorizontalFlip(0.5)
  * Step-based budget: batch_size=128, max_steps=3000, eval_every_steps=100, early_stop_patience=5 on VAL Macro-F1
  * AdamW with linear warmup + cosine LR decay
  * Zero TEST leakage during training (test_images/test_labels are never loaded in train_m2_classifier)
  * Logs every run to results/runs/<run_id>.json via RunLogger and SHA-256 to results/checkpoints.csv
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data.dataset import ImageNetSubsetDataset, build_transforms, load_norm_stats
from src.models.m2_classifiers import (
    ARCH_REGISTRY,
    build_m2_classifier,
    canonical_arch_name,
    count_parameters,
)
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


def build_train_val_loaders(
    cfg: Dict[str, Any],
    label_fraction: float,
    batch_size: int,
    augment_train: bool,
    normalize: bool,
    seed: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Load ONLY TRAIN and VAL splits from dataset_64x64.npz (zero TEST access)."""
    npz_path = Path(cfg["data"]["dataset_npz_path"])
    stats_path = Path(cfg["data"]["stats_path"])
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

    mean, std = load_norm_stats(stats_path) if normalize else (None, None)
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
        persistent_workers=num_workers > 0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    max_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 1e-3,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio * base_lr."""
    warmup = max(0, min(warmup_steps, max_steps))

    def lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(warmup)
        if max_steps <= warmup:
            return 1.0
        progress = float(current_step - warmup) / float(max(1, max_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate classification loss, Top-1 accuracy, Macro-F1, and latency."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)
        logits = model(imgs)
        loss = F.cross_entropy(logits, labels_dev, reduction="sum")
        total_loss += float(loss.item())
        total_samples += int(labels.size(0))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(labels.numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": float((y_pred == y_true).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "num_samples": int(total_samples),
        "inference_ms_per_img": round((elapsed / max(total_samples, 1)) * 1000.0, 4),
    }


def _register_checkpoint_safe(
    ckpt_mgr: CheckpointManager,
    run_id: str,
    model_type: str,
    ckpt_path: Path,
    notes: str,
) -> str:
    """Register SHA-256 in results/checkpoints.csv preserving the repo's 3-col schema if present."""
    csv_path = ckpt_mgr.checkpoints_csv
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if "filename" not in header and header == ["run_id", "checkpoint", "sha256"]:
            sha256 = compute_sha256(ckpt_path)
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r["run_id"] != run_id]
            try:
                rel_ckpt = ckpt_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
            except Exception:
                rel_ckpt = ckpt_path.as_posix()
            rows.append({"run_id": run_id, "checkpoint": rel_ckpt, "sha256": sha256})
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


def load_m2_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load any saved Milestone 2 Step 1 classifier checkpoint for Steps 2, 3, 4, or 5."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    kwargs = dict(ckpt.get("model_kwargs", {}))
    arch = kwargs.pop("arch", None) or ckpt.get("extra", {}).get("arch")
    if arch is None:
        raise KeyError(f"Checkpoint {ckpt_path} missing 'arch' in model_kwargs/extra.")
    model = build_m2_classifier(arch, **kwargs)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device), ckpt


@torch.no_grad()
def evaluate_m2_checkpoint(
    ckpt_path: str | Path,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    split: str = "test",
    batch_size: int = 128,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate a saved Milestone 2 classifier checkpoint once on VAL or TEST."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")

    if isinstance(config_path, dict):
        cfg = copy.deepcopy(config_path)
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt = load_m2_checkpoint(ckpt_path, device=torch_device)
    normalize = bool(ckpt.get("extra", {}).get("normalize", True))

    npz_path = Path(cfg["data"]["dataset_npz_path"])
    stats_path = Path(cfg["data"]["stats_path"])
    image_size = int(cfg["data"]["image_size"])
    mean, std = load_norm_stats(stats_path) if normalize else (None, None)
    eval_tf = build_transforms(image_size, augment=False, normalize=normalize, mean=mean, std=std)

    with np.load(npz_path, allow_pickle=False) as data:
        imgs = data[f"{split}_images"]
        lbls = data[f"{split}_labels"]

    loader = DataLoader(
        ImageNetSubsetDataset(imgs, lbls, transform=eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    return evaluate_loader(model, loader, torch_device)


def train_m2_classifier(
    run_id: str,
    arch: str,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    label_fraction: float = 1.0,
    normalize: bool = True,
    seed: int = 42,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.0,
    warmup_steps: int = 150,
    use_cosine: bool = True,
    grad_clip_norm: float = 1.0,
    max_steps: Optional[int] = None,
    eval_every_steps: Optional[int] = None,
    patience: Optional[int] = None,
    batch_size: Optional[int] = None,
    ckpt_dir: str | Path = "checkpoints",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    device: Optional[str] = None,
    num_workers: int = 0,
    member: str = "Amr Hisham Nagy",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one Milestone 2 Step 1 classifier from random scratch initialization."""
    canonical_arch = canonical_arch_name(arch)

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

    train_loader, val_loader, n_train, n_val = build_train_val_loaders(
        cfg=cfg,
        label_fraction=label_fraction,
        batch_size=batch_size,
        augment_train=True,
        normalize=normalize,
        seed=seed,
        num_workers=num_workers,
    )

    model_ctor_kwargs: Dict[str, Any] = {
        "num_classes": num_classes,
        "dropout": dropout,
    }
    model = build_m2_classifier(canonical_arch, **model_ctor_kwargs).to(torch_device)
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = (
        build_warmup_cosine_scheduler(optimizer, max_steps=max_steps, warmup_steps=warmup_steps)
        if use_cosine
        else None
    )

    run_config = {
        "milestone": 2,
        "step": "step1_classifiers",
        "arch": canonical_arch,
        "model_kwargs": {"arch": canonical_arch, **model_ctor_kwargs},
        "pretrained": False,
        "label_fraction": label_fraction,
        "normalize": normalize,
        "norm_stats_path": str(cfg["data"]["stats_path"]) if normalize else None,
        "augment_train": True,
        "optimizer": "AdamW",
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "scheduler": "warmup_cosine" if use_cosine else "constant",
        "warmup_steps": warmup_steps if use_cosine else 0,
        "grad_clip_norm": grad_clip_norm,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "early_stop_patience": patience,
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
                        print(
                            f"[{run_id}] Early stopping at step {step} "
                            f"(no VAL Macro-F1 improvement for {patience} evals)."
                        )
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
            model_type="m2_classifier",
            model_kwargs={"arch": canonical_arch, **model_ctor_kwargs},
            extra={
                "milestone": 2,
                "arch": canonical_arch,
                "label_fraction": label_fraction,
                "seed": seed,
                "normalize": normalize,
                "norm_stats_path": str(cfg["data"]["stats_path"]) if normalize else None,
            },
        )
        _register_checkpoint_safe(
            ckpt_mgr=ckpt_mgr,
            run_id=run_id,
            model_type="m2_classifier",
            ckpt_path=best_ckpt_path,
            notes=f"arch={canonical_arch}, best_val_macro_f1={best_val_f1:.4f}",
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Milestone 2 Step 1 classifiers from scratch (SmallResNet, SmallMobileNetV2, SmallViT)."
    )
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--arch", type=str, choices=list(ARCH_REGISTRY.keys()), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--label-fraction", type=float, default=1.0)
    parser.add_argument("--no-normalize", action="store_true", help="Use [0, 1] inputs instead of norm_stats.json.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--no-cosine", action="store_true")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--member", type=str, default="Amr Hisham Nagy")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_m2_classifier(
        run_id=args.run_id,
        arch=args.arch,
        config_path=args.config,
        data_path=args.data,
        label_fraction=args.label_fraction,
        normalize=not args.no_normalize,
        seed=args.seed,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        warmup_steps=args.warmup_steps,
        use_cosine=not args.no_cosine,
        grad_clip_norm=args.grad_clip_norm,
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience=args.patience,
        batch_size=args.batch_size,
        ckpt_dir=args.ckpt_dir,
        runs_dir=args.runs_dir,
        checkpoints_csv=args.checkpoints_csv,
        device=args.device,
        num_workers=args.num_workers,
        member=args.member,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
