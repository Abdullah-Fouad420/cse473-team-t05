"""Shared fair-comparison classifier trainer for CSE473 Milestone 1, Step 4A (Team T05 — Amr).

Supports three modes built on Michelle's pre-trained ConvAutoencoder encoder:
  * frozen_linear : Frozen ConvEncoder + LinearProbe(128, 10) trained on cached latents
  * frozen_mlp    : Frozen ConvEncoder + 1-hidden-layer MLPProbe trained on cached latents
  * finetune      : End-to-end unfrozen ConvEncoder + LinearProbe(128, 10) (Habib parity contract)

Key fair-comparison invariants:
  * Inputs are strictly in [0, 1] (normalize=False) to match pre-trained AE BatchNorm statistics.
  * Step-based budget (default max_steps=3000, eval_every_steps=100, early_stop_patience=5 on VAL Macro-F1).
  * Frozen modes set encoder.eval() AND requires_grad=False so neither weights nor BatchNorm buffers change.
  * Fine-tune mode enables shared train augmentations (RandomCrop(64, padding=4, reflect) + RandomHorizontalFlip(0.5))
    and supports differential learning rates via --encoder-lr-mult.
  * Zero TEST leakage: TEST arrays are never loaded or evaluated here.
  * All saved checkpoints wrap EncoderClassifier(encoder, head) for seamless src.eval_checkpoint compatibility.
"""
from __future__ import annotations

import argparse
import copy
import csv
import random
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import ImageNetSubsetDataset, build_transforms
from src.models.autoencoder import ConvEncoder, count_trainable_params
from src.models.classifiers import EncoderClassifier, LinearProbe, MLPProbe
from src.utils.tracking import CheckpointManager, RunLogger, compute_sha256

VALID_MODES = ("frozen_linear", "frozen_mlp", "finetune")


def set_seed(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_head_type(mode: str, head_type: Optional[str]) -> str:
    """Resolve and validate classification head type for the chosen training mode."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")

    if mode == "frozen_linear":
        if head_type is not None and head_type != "linear":
            raise ValueError(f"mode='frozen_linear' requires head_type='linear', got {head_type!r}")
        return "linear"
    if mode == "frozen_mlp":
        if head_type is not None and head_type != "mlp":
            raise ValueError(f"mode='frozen_mlp' requires head_type='mlp', got {head_type!r}")
        return "mlp"

    # finetune defaults to 'linear' to enforce the locked Habib parity contract.
    resolved = head_type or "linear"
    if resolved not in ("linear", "mlp"):
        raise ValueError(f"Unsupported head_type {resolved!r}; expected 'linear' or 'mlp'")
    return resolved


def load_pretrained_encoder(ae_ckpt_path: Path) -> Tuple[ConvEncoder, int, Tuple[int, ...]]:
    """Load ConvEncoder weights from a Step 2 ConvAutoencoder checkpoint.

    Supports Michelle's train_ae.py format (state['model']) as well as
    CheckpointManager format (state['model_state_dict']).
    """
    ae_ckpt_path = Path(ae_ckpt_path)
    if not ae_ckpt_path.is_file():
        raise FileNotFoundError(f"AE checkpoint not found: {ae_ckpt_path}")

    state = torch.load(ae_ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        raw_sd = state["model"]
    elif isinstance(state, dict) and "model_state_dict" in state:
        raw_sd = state["model_state_dict"]
    elif isinstance(state, dict):
        raw_sd = state
    else:
        raise ValueError(f"Unrecognized checkpoint structure in {ae_ckpt_path}")

    # Extract encoder sub-dict if this is a full ConvAutoencoder checkpoint.
    if any(k.startswith("encoder.") for k in raw_sd):
        enc_sd = {k[len("encoder."):]: v for k, v in raw_sd.items() if k.startswith("encoder.")}
    else:
        enc_sd = raw_sd

    meta_cfg = state.get("config") or state.get("model_kwargs") or {} if isinstance(state, dict) else {}
    if "latent_dim" in meta_cfg:
        latent_dim = int(meta_cfg["latent_dim"])
    elif "fc.weight" in enc_sd:
        latent_dim = int(enc_sd["fc.weight"].shape[0])
    else:
        raise ValueError(f"Could not determine latent_dim from checkpoint {ae_ckpt_path}")

    channels = tuple(int(c) for c in meta_cfg.get("channels", (32, 64, 128)))
    encoder = ConvEncoder(latent_dim=latent_dim, channels=channels)
    encoder.load_state_dict(enc_sd, strict=True)
    return encoder, latent_dim, channels


def build_train_val_loaders(
    cfg: Dict[str, Any],
    label_fraction: float,
    batch_size: int,
    augment_train: bool,
    seed: int,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader, int, int]:
    """Load ONLY TRAIN and VAL splits with normalize=False ([0, 1] inputs).

    Never accesses test_images or test_labels to guarantee zero TEST leakage.
    """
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

    # CRITICAL: normalize=False keeps inputs strictly in [0, 1] matching Michelle's AE.
    train_tf = build_transforms(image_size, augment=augment_train, normalize=False)
    eval_tf = build_transforms(image_size, augment=False, normalize=False)

    train_ds = ImageNetSubsetDataset(train_imgs, train_lbls, transform=train_tf)
    val_ds = ImageNetSubsetDataset(val_imgs, val_lbls, transform=eval_tf)

    generator = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator if shuffle_train else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


@torch.no_grad()
def encode_dataset(
    encoder: ConvEncoder,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode an un-augmented image DataLoader once with a strictly frozen encoder."""
    encoder.eval()
    latents = []
    labels = []
    for imgs, y in loader:
        imgs = imgs.to(device, non_blocking=True)
        z = encoder(imgs)
        latents.append(z.cpu())
        labels.append(y.cpu())
    return torch.cat(latents, dim=0), torch.cat(labels, dim=0)


@torch.no_grad()
def evaluate_model(
    module: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate classification head (on latents) or full EncoderClassifier (on images)."""
    module.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y_dev = y.to(device, non_blocking=True)
        logits = module(x)
        loss = F.cross_entropy(logits, y_dev, reduction="sum")
        total_loss += float(loss.item())
        total_samples += int(y.size(0))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    val_loss = total_loss / max(total_samples, 1)
    val_acc = float((y_pred == y_true).mean())
    val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_macro_f1": val_macro_f1,
    }


def _register_checkpoint_safe(
    ckpt_mgr: CheckpointManager,
    run_id: str,
    model_type: str,
    ckpt_path: Path,
    notes: str,
) -> str:
    """Register checkpoint SHA-256 via CheckpointManager, preserving legacy CSV schema if present."""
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


def train_classifier(
    run_id: str,
    mode: str,
    ae_ckpt: str | Path,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    label_fraction: float = 1.0,
    seed: int = 42,
    lr: float = 1e-3,
    encoder_lr_mult: float = 1.0,
    weight_decay: float = 1e-4,
    dropout: float = 0.0,
    hidden_dim: int = 128,
    head_type: Optional[str] = None,
    max_steps: Optional[int] = None,
    eval_every_steps: Optional[int] = None,
    patience: Optional[int] = None,
    batch_size: Optional[int] = None,
    ckpt_dir: str | Path = "checkpoints",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    device: Optional[str] = None,
    num_workers: int = 0,
    member: str = "Amr",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train a Step 4A classifier (frozen probe or end-to-end fine-tuned AE encoder)."""
    resolved_head_type = resolve_head_type(mode, head_type)
    is_frozen = mode in ("frozen_linear", "frozen_mlp")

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

    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if eval_every_steps <= 0:
        raise ValueError(f"eval_every_steps must be positive, got {eval_every_steps}")

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(seed, torch_device)

    # 1. Load pre-trained ConvEncoder
    encoder, latent_dim, channels = load_pretrained_encoder(Path(ae_ckpt))
    encoder = encoder.to(torch_device)

    # 2. Build classification head
    if resolved_head_type == "linear":
        head: nn.Module = LinearProbe(latent_dim=latent_dim, num_classes=num_classes)
    else:
        head = MLPProbe(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
    head = head.to(torch_device)

    # 3. Configure frozen vs. end-to-end fine-tuning setup & dataloaders
    if is_frozen:
        # Both eval() and requires_grad=False are mandatory so BatchNorm stats never drift.
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

        raw_train_loader, raw_val_loader, n_train, n_val = build_train_val_loaders(
            cfg=cfg,
            label_fraction=label_fraction,
            batch_size=batch_size,
            augment_train=False,
            seed=seed,
            num_workers=num_workers,
            shuffle_train=False,
        )
        z_train, y_train = encode_dataset(encoder, raw_train_loader, torch_device)
        z_val, y_val = encode_dataset(encoder, raw_val_loader, torch_device)

        latent_gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            TensorDataset(z_train, y_train),
            batch_size=batch_size,
            shuffle=True,
            generator=latent_gen,
        )
        val_loader = DataLoader(
            TensorDataset(z_val, y_val),
            batch_size=batch_size,
            shuffle=False,
        )
        train_module: nn.Module = head
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
        augment_train = False
    else:
        for p in encoder.parameters():
            p.requires_grad = True

        train_loader, val_loader, n_train, n_val = build_train_val_loaders(
            cfg=cfg,
            label_fraction=label_fraction,
            batch_size=batch_size,
            augment_train=True,
            seed=seed,
            num_workers=num_workers,
            shuffle_train=True,
        )
        train_module = EncoderClassifier(encoder, head).to(torch_device)
        param_groups = [
            {"params": list(train_module.encoder.parameters()), "lr": lr * encoder_lr_mult},
            {"params": list(train_module.head.parameters()), "lr": lr},
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
        augment_train = True

    trainable_params = count_trainable_params(train_module)
    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in head.parameters())

    run_config = {
        "mode": mode,
        "head_type": resolved_head_type,
        "ae_ckpt": str(ae_ckpt),
        "latent_dim": latent_dim,
        "channels": list(channels),
        "num_classes": num_classes,
        "hidden_dim": hidden_dim if resolved_head_type == "mlp" else None,
        "dropout": dropout if resolved_head_type == "mlp" else 0.0,
        "label_fraction": label_fraction,
        "normalize": False,
        "augment_train": augment_train,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "early_stop_patience": patience,
        "lr": lr,
        "encoder_lr_mult": encoder_lr_mult if not is_frozen else 0.0,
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

    # 4. Strict step-based training loop with VAL Macro-F1 early stopping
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

            if is_frozen:
                encoder.eval()
            train_module.train()

            logits = train_module(batch_x)
            loss = F.cross_entropy(logits, batch_y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            step += 1
            running_loss += float(loss.item()) * int(batch_y.size(0))
            running_samples += int(batch_y.size(0))

            if (step % eval_every_steps == 0) or (step == max_steps):
                train_loss = running_loss / max(running_samples, 1)
                running_loss = 0.0
                running_samples = 0

                val_metrics = evaluate_model(train_module, val_loader, torch_device)
                val_f1 = val_metrics["val_macro_f1"]
                val_acc = val_metrics["val_acc"]
                val_loss = val_metrics["val_loss"]

                run_logger.log_step(
                    {
                        "step": step,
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
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in train_module.state_dict().items()
                    }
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
                        print(
                            f"[{run_id}] Early stopping at step {step} "
                            f"(no VAL Macro-F1 improvement for {patience} evals)."
                        )
                    break

        # 5. Restore best-VAL weights and wrap EncoderClassifier for eval_checkpoint compatibility
        if best_state is not None:
            train_module.load_state_dict(best_state)

        if is_frozen:
            encoder.eval()
            head.eval()
            export_model: nn.Module = EncoderClassifier(encoder, head)
        else:
            train_module.eval()
            export_model = train_module

        model_kwargs: Dict[str, Any] = {
            "latent_dim": latent_dim,
            "head_type": resolved_head_type,
            "num_classes": num_classes,
        }
        if resolved_head_type == "mlp":
            model_kwargs["hidden_dim"] = hidden_dim

        best_ckpt_path = Path(ckpt_dir) / run_id / "best_ckpt.pt"
        ckpt_sha256 = ckpt_mgr.save(
            path=best_ckpt_path,
            model=export_model,
            optimizer=optimizer,
            epoch=epochs_completed,
            global_step=best_step,
            best_val_metric=best_val_f1,
            model_type="encoder_classifier",
            model_kwargs=model_kwargs,
            extra={
                "mode": mode,
                "ae_ckpt": str(ae_ckpt),
                "label_fraction": label_fraction,
                "seed": seed,
                "normalize": False,
                "dropout": dropout if resolved_head_type == "mlp" else 0.0,
            },
        )
        _register_checkpoint_safe(
            ckpt_mgr=ckpt_mgr,
            run_id=run_id,
            model_type="encoder_classifier",
            ckpt_path=best_ckpt_path,
            notes=f"mode={mode}, label_fraction={label_fraction}, best_val_macro_f1={best_val_f1:.4f}",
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
        description="Train Step 4A frozen probes or end-to-end fine-tuned AE classifiers."
    )
    parser.add_argument("--run-id", type=str, required=True, help="Unique run identifier.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=list(VALID_MODES),
        required=True,
        help="Training mode: frozen_linear, frozen_mlp, or finetune.",
    )
    parser.add_argument("--ae-ckpt", type=Path, required=True, help="Path to pre-trained AE checkpoint.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Optional override for dataset_64x64.npz path.")
    parser.add_argument("--label-fraction", type=float, default=1.0, help="1.0 (full TRAIN) or 0.1 (10%% subset).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--encoder-lr-mult",
        type=float,
        default=1.0,
        help="Multiplier on --lr for encoder weights in finetune mode (e.g. 0.1).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate for MLPProbe.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension for MLPProbe.")
    parser.add_argument(
        "--head-type",
        type=str,
        choices=["linear", "mlp"],
        default=None,
        help="Classification head type (auto-inferred from --mode if omitted).",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override classifier.max_steps (default 3000).")
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=None,
        help="Override classifier.eval_every_steps (default 100).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Override classifier.early_stop_patience (default 5; <=0 disables early stopping).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override classifier.batch_size (default 128).")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    parser.add_argument("--device", type=str, default=None, help="Target device (cuda/cpu; auto-detected if omitted).")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--member", type=str, default="Amr")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    train_classifier(
        run_id=args.run_id,
        mode=args.mode,
        ae_ckpt=args.ae_ckpt,
        config_path=args.config,
        data_path=args.data,
        label_fraction=args.label_fraction,
        seed=args.seed,
        lr=args.lr,
        encoder_lr_mult=args.encoder_lr_mult,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        head_type=args.head_type,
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
