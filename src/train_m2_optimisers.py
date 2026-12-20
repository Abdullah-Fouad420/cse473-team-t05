"""Milestone 2 Step 2: Controlled 5-Optimiser Study on Step 1's Winning SmallResNet (Team T05 — Abdullah Fouad).

Holds strictly fixed Amr's Step 1 winning architecture and training contract:
  * Architecture : SmallResNet (dropout=0.2, 2,797,610 params, random Kaiming init, zero pretrained weights)
  * Data scaling : TRAIN-only z-score normalization from configs/norm_stats.json (normalize=True)
  * Augmentation : RandomCrop(64, padding=4, padding_mode="reflect") + RandomHorizontalFlip(p=0.5)
  * Schedule     : batch_size=128, max_steps=3000, eval_every_steps=100, early_stop_patience=5 on VAL Macro-F1
  * LR schedule  : Linear warmup (150 steps) + cosine decay (min_lr_ratio=1e-3), grad_clip_norm=1.0
  * Test hygiene : Zero TEST access during the 15-run sweep or 3-seed confirmation; ONLY the single
                   overall best seed checkpoint is evaluated ONCE on TEST.

Sweep grid (5 PyTorch library optimisers x 3 evenly log-spaced LRs, strict library defaults logged):
  1. sgd_nesterov : SGD(momentum=0.9, nesterov=True, dampening=0.0, weight_decay=0.0) -> [1e-2, 3e-2, 1e-1]
  2. rmsprop      : RMSprop(alpha=0.99, eps=1e-8, momentum=0.0, weight_decay=0.0, centered=False) -> [3e-4, 1e-3, 3e-3]
  3. adam         : Adam(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False) -> [1e-3, 3e-3, 1e-2]
  4. nadam        : NAdam(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, momentum_decay=0.004) -> [1e-3, 3e-3, 1e-2]
  5. adamw        : AdamW(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, amsgrad=False) -> [1e-3, 3e-3, 1e-2]

Usage:
  Full 17-run local GPU sweep + single-shot TEST evaluation:
      python -m src.train_m2_optimisers --device cuda
  Fast 2-step smoke test:
      python -m src.train_m2_optimisers --smoke-test --device cuda
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import ImageNetSubsetDataset, build_transforms, load_norm_stats
from src.models.m2_classifiers import build_m2_classifier, count_parameters
from src.optim.adamw_scratch import AdamWScratch
from src.train_m2_classifier import (
    build_warmup_cosine_scheduler,
    evaluate_loader,
    evaluate_m2_checkpoint,
    set_seed,
)
from src.utils.tracking import CheckpointManager, RunLogger, compute_sha256

# ---------------------------------------------------------------------------
# Locked Milestone 2 Step 1 Winner & Training Contract
# ---------------------------------------------------------------------------
LOCKED_ARCH = "small_resnet"
LOCKED_DROPOUT = 0.2
LOCKED_NUM_CLASSES = 10
LOCKED_BATCH_SIZE = 128
LOCKED_MAX_STEPS = 3000
LOCKED_EVAL_EVERY_STEPS = 100
LOCKED_PATIENCE = 5
LOCKED_WARMUP_STEPS = 150
LOCKED_MIN_LR_RATIO = 1e-3
LOCKED_GRAD_CLIP_NORM = 1.0
LOCKED_SWEEP_SEED = 42
LOCKED_CONFIRM_SEEDS: Tuple[int, int, int] = (42, 123, 456)
DEFAULT_MEMBER = "Abdullah Fouad"

# Approved 5 optimisers x 3 evenly log-spaced LRs (label tag, float value)
OPTIMISER_ORDER: Tuple[str, ...] = (
    "sgd_nesterov",
    "rmsprop",
    "adam",
    "nadam",
    "adamw",
)

OPTIMISER_DISPLAY_NAMES: Dict[str, str] = {
    "sgd_nesterov": "SGD + Nesterov",
    "rmsprop": "RMSprop",
    "adam": "Adam",
    "nadam": "NAdam",
    "adamw": "AdamW",
}

SWEEP_LR_GRID: Dict[str, List[Tuple[str, float]]] = {
    "sgd_nesterov": [("1e-2", 1e-2), ("3e-2", 3e-2), ("1e-1", 1e-1)],
    "rmsprop": [("3e-4", 3e-4), ("1e-3", 1e-3), ("3e-3", 3e-3)],
    "adam": [("1e-3", 1e-3), ("3e-3", 3e-3), ("1e-2", 1e-2)],
    "nadam": [("1e-3", 1e-3), ("3e-3", 3e-3), ("1e-2", 1e-2)],
    "adamw": [("1e-3", 1e-3), ("3e-3", 3e-3), ("1e-2", 1e-2)],
}


def make_run_id(opt_name: str, lr_tag: str, seed: int = LOCKED_SWEEP_SEED) -> str:
    """Construct canonical Step 2 run_id: m2_s2_<opt>_lr<tag>_s<seed>."""
    return f"m2_s2_{opt_name}_lr{lr_tag}_s{seed}"


def build_optimizer(
    opt_name: str,
    params: Any,
    lr: float,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Instantiate one of the 5 library optimisers with strict PyTorch defaults.

    Returns ``(optimizer, logged_kwargs)`` so every hyperparameter—including library
    defaults—is explicitly recorded in ``config["optimizer_kwargs"]``.
    """
    key = opt_name.strip().lower()
    if key == "sgd_nesterov":
        kwargs = dict(lr=lr, momentum=0.9, dampening=0.0, weight_decay=0.0, nesterov=True)
        return torch.optim.SGD(params, **kwargs), {"class": "torch.optim.SGD", **kwargs}
    if key == "rmsprop":
        kwargs = dict(lr=lr, alpha=0.99, eps=1e-8, weight_decay=0.0, momentum=0.0, centered=False)
        return torch.optim.RMSprop(params, **kwargs), {"class": "torch.optim.RMSprop", **kwargs}
    if key == "adam":
        kwargs = dict(lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False)
        return torch.optim.Adam(params, **kwargs), {"class": "torch.optim.Adam", **kwargs}
    if key == "nadam":
        kwargs = dict(
            lr=lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            momentum_decay=4e-3,
            decoupled_weight_decay=False,
        )
        return torch.optim.NAdam(params, **kwargs), {"class": "torch.optim.NAdam", **kwargs}
    if key == "adamw":
        kwargs = dict(lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False)
        return torch.optim.AdamW(params, **kwargs), {"class": "torch.optim.AdamW", **kwargs}
    if key == "adamw_scratch":
        kwargs = dict(lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
        return AdamWScratch(params, **kwargs), {"class": "src.optim.AdamWScratch", **kwargs}
    raise ValueError(f"Unknown optimiser {opt_name!r}; expected one of {OPTIMISER_ORDER}")


def compute_steps_to_90pct_best_val_acc(history: Sequence[Dict[str, Any]]) -> Optional[int]:
    """Return earliest logged step reaching >= 90% of the run's own peak VAL accuracy."""
    valid = [
        h
        for h in history
        if h.get("val_acc") is not None and math.isfinite(float(h["val_acc"]))
    ]
    if not valid:
        return None
    peak_val_acc = max(float(h["val_acc"]) for h in valid)
    if peak_val_acc <= 0.0:
        return None
    threshold = 0.90 * peak_val_acc
    for h in valid:
        if float(h["val_acc"]) >= threshold - 1e-12:
            return int(h["step"])
    return None


def upsert_checkpoint_csv(
    csv_path: Path,
    run_id: str,
    ckpt_path: Path,
    sha256: Optional[str] = None,
) -> str:
    """Upsert a strict 3-column ``run_id,checkpoint,sha256`` row while preserving all other lines verbatim.

    Unlike ``csv.DictReader`` + ``DictWriter``, line-preserving upsert never crashes on or alters
    pre-existing teammate rows (even if an earlier branch wrote an irregular row).
    """
    csv_path = Path(csv_path)
    ckpt_path = Path(ckpt_path)
    digest = sha256 or compute_sha256(ckpt_path)

    try:
        rel_ckpt = ckpt_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:
        rel_ckpt = ckpt_path.as_posix()

    new_line = f"{run_id},{rel_ckpt},{digest}"

    lines: List[str] = []
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        raw_lines = csv_path.read_text(encoding="utf-8").splitlines()
        if raw_lines:
            header = raw_lines[0].strip()
            lines.append(header)
            for line in raw_lines[1:]:
                stripped = line.strip()
                if not stripped:
                    continue
                row_run_id = stripped.split(",", 1)[0].strip()
                if row_run_id == run_id:
                    continue
                lines.append(line)
    if not lines:
        lines.append("run_id,checkpoint,sha256")
    lines.append(new_line)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_path, csv_path)
    return digest


def load_train_val_arrays(
    npz_path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load ONLY TRAIN and VAL numpy arrays into RAM (zero TEST split access)."""
    with np.load(npz_path, allow_pickle=False) as data:
        train_imgs = np.array(data["train_images"], copy=True)
        train_lbls = np.array(data["train_labels"], copy=True)
        val_imgs = np.array(data["val_images"], copy=True)
        val_lbls = np.array(data["val_labels"], copy=True)
    return train_imgs, train_lbls, val_imgs, val_lbls


def _build_loaders_from_arrays(
    arrays: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    image_size: int,
    stats_path: Path,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Create TRAIN (augmented + normalized) and VAL (normalized) DataLoaders."""
    train_imgs, train_lbls, val_imgs, val_lbls = arrays
    mean, std = load_norm_stats(stats_path)
    train_tf = build_transforms(image_size, augment=True, normalize=True, mean=mean, std=std)
    eval_tf = build_transforms(image_size, augment=False, normalize=True, mean=mean, std=std)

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


def _model_params_are_finite(model: nn.Module) -> bool:
    for p in model.parameters():
        if not torch.isfinite(p).all():
            return False
    return True


def train_single_optimiser_run(
    run_id: str,
    opt_name: str,
    lr: float,
    lr_tag: str,
    seed: int = LOCKED_SWEEP_SEED,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    preloaded_arrays: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    max_steps: int = LOCKED_MAX_STEPS,
    eval_every_steps: int = LOCKED_EVAL_EVERY_STEPS,
    patience: int = LOCKED_PATIENCE,
    batch_size: int = LOCKED_BATCH_SIZE,
    warmup_steps: int = LOCKED_WARMUP_STEPS,
    grad_clip_norm: float = LOCKED_GRAD_CLIP_NORM,
    ckpt_dir: str | Path = "checkpoints/m2_s2",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    device: Optional[str] = None,
    num_workers: int = 0,
    member: str = DEFAULT_MEMBER,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one controlled Step 2 run of SmallResNet with a specific (optimiser, lr, seed).

    Auto-resumes by skipping runs whose JSON already has ``status in ("completed", "diverged")``
    unless ``force=True``. Never accesses TEST data.
    """
    runs_dir_p = Path(runs_dir)
    run_json_path = runs_dir_p / f"{run_id}.json"
    if not force and run_json_path.is_file():
        existing = json.loads(run_json_path.read_text(encoding="utf-8"))
        if existing.get("status") in ("completed", "diverged"):
            if verbose:
                fm = existing.get("final_metrics", {})
                f1_val = fm.get("best_val_macro_f1")
                f1_str = f"{f1_val * 100:.2f}%" if isinstance(f1_val, (int, float)) else "N/A"
                print(
                    f"[{run_id}] SKIPPED (status={existing['status']}, VAL F1={f1_str})"
                )
            return {
                "run_id": run_id,
                "record": existing,
                "final_metrics": existing.get("final_metrics", {}),
                "best_ckpt_path": Path(ckpt_dir) / run_id / "best_ckpt.pt",
                "skipped": True,
            }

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

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if torch_device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    set_seed(seed, torch_device)

    arrays = preloaded_arrays if preloaded_arrays is not None else load_train_val_arrays(npz_path)
    train_loader, val_loader, n_train, n_val = _build_loaders_from_arrays(
        arrays=arrays,
        image_size=image_size,
        stats_path=stats_path,
        batch_size=batch_size,
        seed=seed,
        num_workers=num_workers,
    )

    model_ctor_kwargs: Dict[str, Any] = {
        "num_classes": LOCKED_NUM_CLASSES,
        "dropout": LOCKED_DROPOUT,
    }
    model = build_m2_classifier(LOCKED_ARCH, **model_ctor_kwargs).to(torch_device)
    total_params = count_parameters(model, trainable_only=False)
    trainable_params = count_parameters(model, trainable_only=True)

    optimizer, optimizer_kwargs = build_optimizer(opt_name, model.parameters(), lr=lr)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=LOCKED_MIN_LR_RATIO,
    )

    run_config: Dict[str, Any] = {
        "milestone": 2,
        "step": "step2_optimisers",
        "arch": LOCKED_ARCH,
        "model_kwargs": {"arch": LOCKED_ARCH, **model_ctor_kwargs},
        "pretrained": False,
        "label_fraction": 1.0,
        "normalize": True,
        "norm_stats_path": str(stats_path),
        "augment_train": True,
        "optimizer": opt_name,
        "optimizer_display": OPTIMISER_DISPLAY_NAMES.get(opt_name, opt_name),
        "optimizer_kwargs": optimizer_kwargs,
        "lr": lr,
        "lr_tag": lr_tag,
        "dropout": LOCKED_DROPOUT,
        "scheduler": "warmup_cosine",
        "warmup_steps": warmup_steps,
        "min_lr_ratio": LOCKED_MIN_LR_RATIO,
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

    # If force=True and an old JSON exists, delete it so RunLogger starts fresh cleanly.
    if force and run_json_path.is_file():
        run_json_path.unlink()

    run_logger = RunLogger(
        run_id=run_id,
        member=member,
        config=run_config,
        seed=seed,
        runs_dir=str(runs_dir_p),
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
    diverged = False
    diverged_reason: Optional[str] = None

    running_loss = 0.0
    running_correct = 0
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

            if not torch.isfinite(loss):
                diverged = True
                diverged_reason = f"Non-finite training loss ({loss.item()}) at step {step + 1}"
                if verbose:
                    print(f"[{run_id}] DIVERGED: {diverged_reason}")
                break

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()
            scheduler.step()

            step += 1
            batch_n = int(batch_y.size(0))
            running_loss += float(loss.item()) * batch_n
            running_correct += int((logits.detach().argmax(dim=1) == batch_y).sum().item())
            running_samples += batch_n

            if (step % eval_every_steps == 0) or (step == max_steps):
                if not _model_params_are_finite(model):
                    diverged = True
                    diverged_reason = f"Non-finite model weights detected at step {step}"
                    if verbose:
                        print(f"[{run_id}] DIVERGED: {diverged_reason}")
                    break

                train_loss = running_loss / max(running_samples, 1)
                train_acc = running_correct / max(running_samples, 1)
                running_loss = 0.0
                running_correct = 0
                running_samples = 0

                val_metrics = evaluate_loader(model, val_loader, torch_device)
                val_f1 = val_metrics["macro_f1"]
                val_acc = val_metrics["acc"]
                val_loss = val_metrics["loss"]
                cur_lr = float(optimizer.param_groups[0]["lr"])

                if not (math.isfinite(val_loss) and math.isfinite(val_acc) and math.isfinite(val_f1)):
                    diverged = True
                    diverged_reason = f"Non-finite validation metrics at step {step}"
                    if verbose:
                        print(f"[{run_id}] DIVERGED: {diverged_reason}")
                    break

                run_logger.log_step(
                    {
                        "step": step,
                        "lr": round(cur_lr, 8),
                        "train_loss": round(train_loss, 6),
                        "train_acc": round(train_acc, 4),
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
                        f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
                        f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                        f"val_f1={val_f1:.4f} | best_f1={best_val_f1:.4f}"
                    )

                if patience > 0 and no_improve_evals >= patience:
                    early_stopped = True
                    if verbose:
                        print(
                            f"[{run_id}] Early stopping at step {step} "
                            f"(no VAL Macro-F1 improvement for {patience} evals)."
                        )
                    break

        steps_to_90 = compute_steps_to_90pct_best_val_acc(run_logger.record["history"])
        peak_val_acc = (
            max(float(h["val_acc"]) for h in run_logger.record["history"])
            if run_logger.record["history"]
            else 0.0
        )

        best_ckpt_path = Path(ckpt_dir) / run_id / "best_ckpt.pt"
        ckpt_sha256: Optional[str] = None
        if best_state is not None:
            model.load_state_dict(best_state)
            model.eval()
            ckpt_sha256 = ckpt_mgr.save(
                path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epochs_completed,
                global_step=best_step,
                best_val_metric=best_val_f1,
                model_type="m2_classifier",
                model_kwargs={"arch": LOCKED_ARCH, **model_ctor_kwargs},
                extra={
                    "milestone": 2,
                    "step": "step2_optimisers",
                    "arch": LOCKED_ARCH,
                    "optimizer": opt_name,
                    "optimizer_kwargs": optimizer_kwargs,
                    "lr": lr,
                    "seed": seed,
                    "normalize": True,
                    "norm_stats_path": str(stats_path),
                },
            )
            upsert_checkpoint_csv(
                csv_path=Path(checkpoints_csv),
                run_id=run_id,
                ckpt_path=best_ckpt_path,
                sha256=ckpt_sha256,
            )

        try:
            ckpt_rel = best_ckpt_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except Exception:
            ckpt_rel = best_ckpt_path.as_posix()

        final_metrics: Dict[str, Any] = {
            "best_step": best_step,
            "steps_executed": step,
            "epochs_completed": epochs_completed,
            "early_stopped": early_stopped,
            "diverged": diverged,
            "diverged_reason": diverged_reason,
            "best_val_macro_f1": round(best_val_f1, 4) if best_val_f1 >= 0.0 else None,
            "best_val_acc": round(best_val_acc, 4) if best_state is not None else None,
            "peak_val_acc": round(peak_val_acc, 4) if run_logger.record["history"] else None,
            "best_val_loss": round(best_val_loss, 6) if math.isfinite(best_val_loss) else None,
            "steps_to_90pct_best_val_acc": steps_to_90,
            "trainable_params": trainable_params,
            "total_params": total_params,
            "best_checkpoint": ckpt_rel if ckpt_sha256 else None,
            "checkpoint_sha256": ckpt_sha256,
        }
        status = "diverged" if diverged else "completed"
        run_logger.finish(final_metrics, status=status)
        return {
            "run_id": run_id,
            "record": run_logger.record,
            "final_metrics": final_metrics,
            "best_ckpt_path": best_ckpt_path,
            "skipped": False,
        }
    except Exception as exc:
        run_logger.finish(
            {"steps_executed": step, "error": f"{type(exc).__name__}: {exc}"},
            status="failed",
        )
        raise


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    vals = [float(v) for v in values]
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def run_full_step2_study(
    config_path: str | Path = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    ckpt_dir: str | Path = "checkpoints/m2_s2",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    summary_path: str | Path = "results/m2_step2_summary.json",
    device: Optional[str] = None,
    num_workers: int = 0,
    max_steps: int = LOCKED_MAX_STEPS,
    eval_every_steps: int = LOCKED_EVAL_EVERY_STEPS,
    patience: int = LOCKED_PATIENCE,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run all 15 sweep runs, select best (optimiser, lr) by VAL Macro-F1, run 2 extra seeds,
    and evaluate ONLY the single best seed checkpoint ONCE on TEST.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    npz_path = Path(cfg["data"]["dataset_npz_path"])
    preloaded = load_train_val_arrays(npz_path)

    # ------------------------------------------------------------------
    # Stage 1: 15-run controlled sweep (5 optimisers x 3 log-spaced LRs, seed=42)
    # ------------------------------------------------------------------
    sweep_results: List[Dict[str, Any]] = []
    total_sweep = sum(len(v) for v in SWEEP_LR_GRID.values())
    idx = 0
    for opt_name in OPTIMISER_ORDER:
        for lr_tag, lr_val in SWEEP_LR_GRID[opt_name]:
            idx += 1
            run_id = make_run_id(opt_name, lr_tag, seed=LOCKED_SWEEP_SEED)
            print(f"\n=== [{idx:02d}/{total_sweep}] {run_id} ({opt_name}, lr={lr_tag}, seed={LOCKED_SWEEP_SEED}) ===")
            res = train_single_optimiser_run(
                run_id=run_id,
                opt_name=opt_name,
                lr=lr_val,
                lr_tag=lr_tag,
                seed=LOCKED_SWEEP_SEED,
                config_path=cfg,
                preloaded_arrays=preloaded,
                max_steps=max_steps,
                eval_every_steps=eval_every_steps,
                patience=patience,
                ckpt_dir=ckpt_dir,
                runs_dir=runs_dir,
                checkpoints_csv=checkpoints_csv,
                device=device,
                num_workers=num_workers,
                force=force,
                verbose=verbose,
            )
            sweep_results.append(res["record"])

    completed_sweep = [
        r
        for r in sweep_results
        if r.get("status") == "completed" and r.get("final_metrics", {}).get("best_val_macro_f1") is not None
    ]
    if not completed_sweep:
        raise RuntimeError("No completed sweep runs available to select a winning (optimiser, lr).")

    # Select overall best (optimiser, lr) strictly by VAL Macro-F1 (tie-break: VAL Acc)
    sweep_winner = max(
        completed_sweep,
        key=lambda r: (
            float(r["final_metrics"]["best_val_macro_f1"]),
            float(r["final_metrics"].get("best_val_acc") or 0.0),
        ),
    )
    win_opt = str(sweep_winner["config"]["optimizer"])
    win_lr = float(sweep_winner["config"]["lr"])
    win_lr_tag = str(sweep_winner["config"]["lr_tag"])

    print(
        f"\n>>> Sweep Winner (VAL Macro-F1): {win_opt} @ lr={win_lr_tag} "
        f"(VAL F1={sweep_winner['final_metrics']['best_val_macro_f1']*100:.2f}%, "
        f"VAL Acc={sweep_winner['final_metrics']['best_val_acc']*100:.2f}%)"
    )

    # ------------------------------------------------------------------
    # Stage 2: 2 additional seeds (123, 456) for the overall best (optimiser, lr)
    # ------------------------------------------------------------------
    seed_records: List[Dict[str, Any]] = [sweep_winner]
    for extra_seed in LOCKED_CONFIRM_SEEDS:
        if extra_seed == LOCKED_SWEEP_SEED:
            continue
        run_id = make_run_id(win_opt, win_lr_tag, seed=extra_seed)
        print(f"\n=== [3-Seed Confirm] {run_id} ({win_opt}, lr={win_lr_tag}, seed={extra_seed}) ===")
        res = train_single_optimiser_run(
            run_id=run_id,
            opt_name=win_opt,
            lr=win_lr,
            lr_tag=win_lr_tag,
            seed=extra_seed,
            config_path=cfg,
            preloaded_arrays=preloaded,
            max_steps=max_steps,
            eval_every_steps=eval_every_steps,
            patience=patience,
            ckpt_dir=ckpt_dir,
            runs_dir=runs_dir,
            checkpoints_csv=checkpoints_csv,
            device=device,
            num_workers=num_workers,
            force=force,
            verbose=verbose,
        )
        seed_records.append(res["record"])

    valid_seeds = [
        r
        for r in seed_records
        if r.get("status") == "completed" and r.get("final_metrics", {}).get("best_val_macro_f1") is not None
    ]
    if not valid_seeds:
        raise RuntimeError("No completed seed runs found for the winning setting.")

    val_f1s = [float(r["final_metrics"]["best_val_macro_f1"]) for r in valid_seeds]
    val_accs = [float(r["final_metrics"]["best_val_acc"]) for r in valid_seeds]
    s90s = [
        float(r["final_metrics"]["steps_to_90pct_best_val_acc"])
        for r in valid_seeds
        if r["final_metrics"].get("steps_to_90pct_best_val_acc") is not None
    ]
    times = [float(r["training_time_sec"]) for r in valid_seeds]

    f1_mean, f1_std = _mean_std(val_f1s)
    acc_mean, acc_std = _mean_std(val_accs)
    s90_mean, s90_std = _mean_std(s90s) if s90s else (0.0, 0.0)
    time_mean, time_std = _mean_std(times)

    # Pick the SINGLE best seed run by VAL Macro-F1 (tie-break: VAL Acc)
    best_seed_record = max(
        valid_seeds,
        key=lambda r: (
            float(r["final_metrics"]["best_val_macro_f1"]),
            float(r["final_metrics"].get("best_val_acc") or 0.0),
        ),
    )
    best_run_id = best_seed_record["run_id"]
    best_ckpt_path = Path(ckpt_dir) / best_run_id / "best_ckpt.pt"
    if not best_ckpt_path.is_file() and best_seed_record["final_metrics"].get("best_checkpoint"):
        best_ckpt_path = Path(best_seed_record["final_metrics"]["best_checkpoint"])

    # ------------------------------------------------------------------
    # Stage 3: Single-shot TEST evaluation on ONLY the single best seed checkpoint
    # ------------------------------------------------------------------
    best_json_path = Path(runs_dir) / f"{best_run_id}.json"
    best_record_disk = json.loads(best_json_path.read_text(encoding="utf-8"))
    if best_record_disk.get("final_metrics", {}).get("test_macro_f1") is None or force:
        print(f"\n=== [Single-Shot TEST Evaluation] {best_run_id} ({best_ckpt_path}) ===")
        test_metrics = evaluate_m2_checkpoint(
            ckpt_path=best_ckpt_path,
            config_path=cfg,
            split="test",
            batch_size=LOCKED_BATCH_SIZE,
            device=device,
        )
        best_record_disk["final_metrics"]["test_macro_f1"] = round(test_metrics["macro_f1"], 4)
        best_record_disk["final_metrics"]["test_acc"] = round(test_metrics["acc"], 4)
        best_record_disk["final_metrics"]["test_loss"] = round(test_metrics["loss"], 6)
        best_record_disk["final_metrics"]["inference_ms_per_img"] = test_metrics["inference_ms_per_img"]
        best_record_disk["final_metrics"]["is_step2_winner"] = True
        best_record_disk["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        tmp_json = best_json_path.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(best_record_disk, indent=2), encoding="utf-8")
        os.replace(tmp_json, best_json_path)
    else:
        print(f"\n=== [TEST Already Logged] {best_run_id} — skipping duplicate TEST evaluation ===")

    bfm = best_record_disk["final_metrics"]
    print(
        f"WINNER {best_run_id}: VAL F1={bfm['best_val_macro_f1']*100:.2f}% | "
        f"VAL Acc={bfm['best_val_acc']*100:.2f}% | "
        f"3-Seed VAL F1={f1_mean*100:.2f} ± {f1_std*100:.2f}% | "
        f"TEST F1={bfm['test_macro_f1']*100:.2f}% | TEST Acc={bfm['test_acc']*100:.2f}%"
    )

    summary = {
        "milestone": 2,
        "step": "step2_optimisers",
        "member": DEFAULT_MEMBER,
        "locked_arch": LOCKED_ARCH,
        "locked_model_kwargs": {
            "arch": LOCKED_ARCH,
            "num_classes": LOCKED_NUM_CLASSES,
            "dropout": LOCKED_DROPOUT,
        },
        "winning_setting": {
            "optimizer": win_opt,
            "optimizer_display": OPTIMISER_DISPLAY_NAMES.get(win_opt, win_opt),
            "lr": win_lr,
            "lr_tag": win_lr_tag,
            "optimizer_kwargs": sweep_winner["config"]["optimizer_kwargs"],
        },
        "three_seed_stats": {
            "seeds": [int(r["seed"]) for r in valid_seeds],
            "run_ids": [r["run_id"] for r in valid_seeds],
            "val_macro_f1_mean": round(f1_mean, 4),
            "val_macro_f1_std": round(f1_std, 4),
            "val_acc_mean": round(acc_mean, 4),
            "val_acc_std": round(acc_std, 4),
            "steps_to_90pct_mean": round(s90_mean, 1),
            "steps_to_90pct_std": round(s90_std, 1),
            "training_time_sec_mean": round(time_mean, 2),
            "training_time_sec_std": round(time_std, 2),
        },
        "best_seed_winner": {
            "run_id": best_run_id,
            "seed": int(best_record_disk["seed"]),
            "gpu": best_record_disk.get("gpu"),
            "best_val_macro_f1": bfm["best_val_macro_f1"],
            "best_val_acc": bfm["best_val_acc"],
            "steps_to_90pct_best_val_acc": bfm["steps_to_90pct_best_val_acc"],
            "test_macro_f1": bfm["test_macro_f1"],
            "test_acc": bfm["test_acc"],
            "test_loss": bfm["test_loss"],
            "inference_ms_per_img": bfm.get("inference_ms_per_img"),
            "best_checkpoint": bfm["best_checkpoint"],
            "checkpoint_sha256": bfm["checkpoint_sha256"],
        },
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary_p = Path(summary_path)
    summary_p.parent.mkdir(parents=True, exist_ok=True)
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Milestone 2 Step 2 controlled 5-optimiser sweep on SmallResNet."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/m2_s2"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    parser.add_argument("--summary-path", type=Path, default=Path("results/m2_step2_summary.json"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=LOCKED_MAX_STEPS)
    parser.add_argument("--eval-every-steps", type=int, default=LOCKED_EVAL_EVERY_STEPS)
    parser.add_argument("--patience", type=int, default=LOCKED_PATIENCE)
    parser.add_argument("--force", action="store_true", help="Re-run even if JSON is already completed.")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 2-step GPU/CPU smoke test in a temporary directory without touching results/.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.smoke_test:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="m2_s2_smoke_") as tmp:
            tmp_p = Path(tmp)
            res = train_single_optimiser_run(
                run_id="m2_s2_smoke_adamw_lr3e-3_s42",
                opt_name="adamw",
                lr=3e-3,
                lr_tag="3e-3",
                seed=42,
                config_path=args.config,
                data_path=args.data,
                max_steps=2,
                eval_every_steps=1,
                patience=5,
                warmup_steps=1,
                ckpt_dir=tmp_p / "checkpoints",
                runs_dir=tmp_p / "runs",
                checkpoints_csv=tmp_p / "checkpoints.csv",
                device=args.device,
                num_workers=args.num_workers,
                verbose=True,
            )
            fm = res["final_metrics"]
            print(
                f"[SMOKE OK] gpu={res['record']['gpu']} | peak_vram={res['record']['peak_vram_mb']} MB | "
                f"val_acc={fm['best_val_acc']} | val_f1={fm['best_val_macro_f1']} | "
                f"s90={fm['steps_to_90pct_best_val_acc']} | sha256={fm['checkpoint_sha256'][:16]}..."
            )
        return

    run_full_step2_study(
        config_path=args.config,
        data_path=args.data,
        ckpt_dir=args.ckpt_dir,
        runs_dir=args.runs_dir,
        checkpoints_csv=args.checkpoints_csv,
        summary_path=args.summary_path,
        device=args.device,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        eval_every_steps=args.eval_every_steps,
        patience=args.patience,
        force=args.force,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
