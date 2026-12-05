"""Pretrained Reference trainer (Classifier 4: ImageNet-1k ResNet-18) for CSE473 Milestone 1, Step 4B.

Scientific Role & Leakage Protocol:
  * Classifier 4 is an UPPER REFERENCE (ceiling), NOT a fair competitor to Classifiers 1-3.
  * ImageNet-1k (ILSVRC-2012) pretrained ResNet-18 was trained on ALL ILSVRC-2012 training
    images, which include our TRAIN and VAL splits. Therefore its VAL scores are optimistically
    leaked; we tune <=8 trials internally on VAL to avoid touching TEST, and compare ResNet-18
    against Classifiers 1-3 strictly on TEST ONLY (official ILSVRC-2012 validation set).
  * Replaces model.fc (512 -> 1000) with nn.Linear(512, 10) -> 11,181,642 trainable params.
  * Supports input_size=224 (bilinear upsample from 64x64) and input_size=64 (ablation)
    after applying Amr's exact 64x64 TRAIN augmentations.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torchvision import models

from src.models.autoencoder import count_trainable_params
from src.train_supervised_baseline import (
    evaluate_classifier,
    load_npz_test,
    load_npz_train_val,
    measure_inference_ms_per_img,
    register_checkpoint_safe,
    retry_win_io,
    set_seed,
    update_run_json_test_metrics,
)
from src.utils.tracking import CheckpointManager, RunLogger

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_pretrained_resnet18(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """Load torchvision ResNet-18 and replace the 1000-class fc head with num_classes."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_resnet_preprocess(
    input_size: int,
    device: torch.device,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Create GPU batch preprocessor: optional bilinear resize to input_size + ImageNet norm."""
    if input_size <= 0:
        raise ValueError(f"input_size must be positive, got {input_size}")

    mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def preprocess(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] != input_size or x.shape[-1] != input_size:
            x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
        return (x - mean_t) / std_t

    return preprocess


def train_resnet_ref(
    run_id: str,
    config_path: str | Path | Dict[str, Any] = "configs/base.yaml",
    data_path: Optional[str | Path] = None,
    input_size: int = 224,
    seed: int = 42,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    use_amp: bool = True,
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
    pretrained: bool = True,
    member: str = "Habib",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Fine-tune ImageNet-1k pretrained ResNet-18 on 100% TRAIN (never loads TEST)."""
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
    amp_enabled = bool(use_amp and torch_device.type == "cuda")
    set_seed(seed, torch_device)

    model = build_pretrained_resnet18(num_classes=num_classes, pretrained=pretrained).to(torch_device)
    preprocess_fn = make_resnet_preprocess(input_size=input_size, device=torch_device)

    # Identical 64x64 TRAIN augmentations & VAL split as Classifiers 2 and 3
    train_loader, val_loader, n_train, n_val = load_npz_train_val(
        cfg=cfg,
        label_fraction=1.0,
        batch_size=batch_size,
        augment_train=True,
        seed=seed,
        num_workers=num_workers,
        normalize=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    trainable_params = count_trainable_params(model)
    total_params = sum(p.numel() for p in model.parameters())

    run_config = {
        "mode": "pretrained_resnet18",
        "backbone": "resnet18",
        "pretrained_weights": "IMAGENET1K_V1" if pretrained else None,
        "val_leaked": True,
        "compare_on": "test_only",
        "input_size": input_size,
        "num_classes": num_classes,
        "label_fraction": 1.0,
        "normalize": "imagenet",
        "augment_train": True,
        "amp": amp_enabled,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every_steps": eval_every_steps,
        "early_stop_patience": patience,
        "lr": lr,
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
    model_kwargs = {"num_classes": num_classes, "input_size": input_size}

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
        if amp_enabled and extra.get("scaler_state_dict") is not None:
            scaler.load_state_dict(extra["scaler_state_dict"])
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
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=torch_device.type, enabled=amp_enabled):
                logits = model(preprocess_fn(batch_x))
                loss = F.cross_entropy(logits, batch_y)

            if amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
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

                val_metrics = evaluate_classifier(
                    model,
                    val_loader,
                    torch_device,
                    preprocess_fn=preprocess_fn,
                    use_amp=amp_enabled,
                )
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
                        model_type="resnet18",
                        model_kwargs=model_kwargs,
                        extra={
                            "mode": "pretrained_resnet18",
                            "input_size": input_size,
                            "val_leaked": True,
                            "seed": seed,
                        },
                    )
                else:
                    no_improve_evals += 1

                if verbose:
                    print(
                        f"[{run_id}] step {step}/{max_steps} (res={input_size}) | "
                        f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                        f"val_acc={val_acc:.4f} | val_f1(leaked)={val_f1:.4f} | best={best_val_f1:.4f}"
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
                        model_type="resnet18",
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
                            "scaler_state_dict": scaler.state_dict() if amp_enabled else None,
                        },
                    )

        if best_ckpt_path.is_file():
            ckpt_mgr.load(best_ckpt_path, model=model, device=str(torch_device))
        model.eval()
        inf_ms = measure_inference_ms_per_img(
            model,
            val_loader,
            torch_device,
            min_batches=100,
            preprocess_fn=preprocess_fn,
            use_amp=amp_enabled,
        )
        ckpt_sha256 = retry_win_io(
            register_checkpoint_safe,
            ckpt_mgr=ckpt_mgr,
            run_id=run_id,
            model_type="resnet18",
            ckpt_path=best_ckpt_path,
            notes=f"mode=pretrained_resnet18, input_size={input_size}, val_leaked=True, best_val_f1={best_val_f1:.4f}",
        )

        final_metrics = {
            "best_step": best_step,
            "steps_executed": step,
            "epochs_completed": epochs_completed,
            "early_stopped": early_stopped,
            "best_val_macro_f1": round(best_val_f1, 4),
            "best_val_acc": round(best_val_acc, 4),
            "best_val_loss": round(best_val_loss, 6),
            "val_leaked": True,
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


def eval_resnet_on_test(
    run_id: str,
    ckpt_path: Path,
    config_path: Path = Path("configs/base.yaml"),
    data_path: Optional[Path] = None,
    runs_dir: Path = Path("results/runs"),
    input_size: Optional[int] = None,
    batch_size: int = 128,
    use_amp: bool = True,
    device: Optional[str] = None,
) -> Dict[str, float]:
    """Run ONE final TEST evaluation for a finalized ResNet-18 checkpoint."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp_enabled = bool(use_amp and torch_device.type == "cuda")

    ckpt = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    kwargs = ckpt.get("model_kwargs", {})
    extra = ckpt.get("extra", {})
    resolved_size = int(input_size or kwargs.get("input_size") or extra.get("input_size") or 224)

    model = build_pretrained_resnet18(
        num_classes=int(kwargs.get("num_classes", 10)),
        pretrained=False,
    ).to(torch_device)
    model.load_state_dict(ckpt["model_state_dict"])
    preprocess_fn = make_resnet_preprocess(input_size=resolved_size, device=torch_device)

    test_loader = load_npz_test(cfg, batch_size=batch_size, normalize=False)
    metrics = evaluate_classifier(
        model,
        test_loader,
        torch_device,
        preprocess_fn=preprocess_fn,
        use_amp=amp_enabled,
    )
    inf_ms = measure_inference_ms_per_img(
        model,
        test_loader,
        torch_device,
        min_batches=100,
        preprocess_fn=preprocess_fn,
        use_amp=amp_enabled,
    )

    run_json = Path(runs_dir) / f"{run_id}.json"
    if run_json.is_file():
        update_run_json_test_metrics(run_json, metrics["acc"], metrics["macro_f1"], inf_ms)

    print(
        f"[TEST] {run_id} (res={resolved_size}): acc={metrics['acc']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}, inf_ms={inf_ms:.4f}"
    )
    return {
        "test_acc": metrics["acc"],
        "test_macro_f1": metrics["macro_f1"],
        "inference_ms_per_img": inf_ms,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Classifier 4: Pretrained ResNet-18 reference (100% only).")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--input-size", type=int, default=224, choices=[64, 224])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--no-amp", action="store_true")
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
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--member", type=str, default="Habib")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.eval_test:
        ckpt_path = args.ckpt or (args.ckpt_dir / args.run_id / "best_ckpt.pt")
        eval_resnet_on_test(
            run_id=args.run_id,
            ckpt_path=ckpt_path,
            config_path=args.config,
            data_path=args.data,
            runs_dir=args.runs_dir,
            input_size=args.input_size,
            batch_size=args.batch_size or 128,
            use_amp=not args.no_amp,
            device=args.device,
        )
        return

    train_resnet_ref(
        run_id=args.run_id,
        config_path=args.config,
        data_path=args.data,
        input_size=args.input_size,
        seed=args.seed,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_amp=not args.no_amp,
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
