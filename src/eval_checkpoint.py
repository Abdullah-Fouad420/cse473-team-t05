import argparse
import csv
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torchvision import models

from src.data.dataset import get_dataloaders
from src.models.autoencoder import ConvAutoencoder, ConvEncoder
from src.models.classifiers import EncoderClassifier, LinearProbe, MLPProbe
from src.utils.tracking import compute_sha256


def verify_checkpoint_hash(ckpt_path: Path, csv_path: Path) -> None:
    """Verify ckpt_path's SHA-256 against results/checkpoints.csv."""
    actual = compute_sha256(ckpt_path)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(f"[WARN] {csv_path} is empty/missing. Computed SHA-256: {actual}")
        return

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["filename"] == ckpt_path.name:
                expected = row["sha256"].strip()
                if actual != expected:
                    raise ValueError(
                        f"SHA-256 MISMATCH for {ckpt_path.name}!\n"
                        f"  Expected: {expected}\n"
                        f"  Actual:   {actual}"
                    )
                print(f"[OK] SHA-256 verified for {ckpt_path.name}: {actual[:16]}...")
                return

    print(f"[WARN] {ckpt_path.name} not listed in {csv_path}. Computed SHA-256: {actual}")


def build_model_from_checkpoint(ckpt: Dict) -> torch.nn.Module:
    """Instantiate the model architecture stored in the checkpoint metadata."""
    model_type = ckpt["model_type"]
    kwargs = ckpt.get("model_kwargs", {})

    if model_type == "autoencoder":
        model = ConvAutoencoder(**kwargs)
    elif model_type == "encoder_classifier":
        latent_dim = kwargs.get("latent_dim", 64)
        head_type = kwargs.get("head_type", "linear")
        num_classes = kwargs.get("num_classes", 10)
        encoder = ConvEncoder(latent_dim=latent_dim)
        head = (
            LinearProbe(latent_dim, num_classes)
            if head_type == "linear"
            else MLPProbe(latent_dim, kwargs.get("hidden_dim", 128), num_classes)
        )
        model = EncoderClassifier(encoder, head)
    elif model_type == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, kwargs.get("num_classes", 10))
    else:
        raise ValueError(f"Unsupported model_type in checkpoint: {model_type}")

    model.load_state_dict(ckpt["model_state_dict"])
    return model


@torch.no_grad()
def evaluate_autoencoder(model: torch.nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_samples = 0

    t0 = time.perf_counter()
    for imgs, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        out = model(imgs)
        recon = out["recon"] if isinstance(out, dict) else out
        # Mean per-pixel MSE summed over batch
        batch_mse = F.mse_loss(recon, imgs, reduction="mean").item()
        total_mse += batch_mse * imgs.size(0)
        total_samples += imgs.size(0)
    elapsed = time.perf_counter() - t0

    return {
        "recon_mse": round(total_mse / total_samples, 6),
        "num_samples": total_samples,
        "inference_ms_per_img": round((elapsed / total_samples) * 1000.0, 4),
    }


@torch.no_grad()
def evaluate_classifier(model: torch.nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_targets = []

    t0 = time.perf_counter()
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(labels.numpy())
    elapsed = time.perf_counter() - t0

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

    return {
        "top1_accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "num_samples": int(len(y_true)),
        "inference_ms_per_img": round((elapsed / len(y_true)) * 1000.0, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate any saved checkpoint on VAL or TEST.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()

    if not args.skip_hash_check:
        verify_checkpoint_hash(args.checkpoint, args.checkpoints_csv)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_model_from_checkpoint(ckpt).to(device)

    is_ae = ckpt["model_type"] == "autoencoder"
    default_normalize = ckpt["model_type"] not in ("autoencoder", "encoder_classifier")
    normalize = ckpt.get("extra", {}).get("normalize", default_normalize)
    loaders = get_dataloaders(
        cfg,
        label_fraction=1.0,
        batch_size=args.batch_size,
        augment_train=False,
        normalize=normalize,
        num_workers=0,
    )
    loader = loaders[args.split]

    metrics = (
        evaluate_autoencoder(model, loader, device)
        if is_ae
        else evaluate_classifier(model, loader, device)
    )
    print(f"=== Evaluation ({args.split.upper()}) — {args.checkpoint.name} ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()