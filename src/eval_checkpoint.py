import argparse
import csv
import math
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple


import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torchvision import models

from src.data.dataset import get_dataloaders
from src.models.autoencoder import ConvAutoencoder, ConvEncoder
from src.models.classifiers import EncoderClassifier, LinearProbe, MLPProbe
from src.models.m2_classifiers import build_m2_classifier
from src.models.vae import ConvVAE
from src.utils.tracking import compute_sha256

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
def verify_checkpoint_hash(ckpt_path: Path, csv_path: Path) -> None:
    """Verify ckpt_path's SHA-256 against results/checkpoints.csv."""
    actual = compute_sha256(ckpt_path)
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        print(f"[WARN] {csv_path} is empty/missing. Computed SHA-256: {actual}")
        return

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader, [])]
        raw_rows = list(reader)

    path_col_idx: Optional[int] = None
    for candidate in ("checkpoint", "path", "filename"):
        if candidate in header:
            path_col_idx = header.index(candidate)
            break
    run_id_idx = header.index("run_id") if "run_id" in header else 0
    sha_idx = header.index("sha256") if "sha256" in header else -1

    parent_and_name = f"{ckpt_path.parent.name}/{ckpt_path.name}"
    ckpt_posix = ckpt_path.as_posix()
    matches = []
    for row in raw_rows:
        if not row or len(row) != len(header):
            continue
        r_run_id = row[run_id_idx].strip()
        r_sha = row[sha_idx].strip() if sha_idx >= 0 else ""
        r_path = row[path_col_idx].strip().replace("\\", "/") if path_col_idx is not None else ""
        if (
            r_path in (ckpt_path.name, parent_and_name)
            or (r_path and ckpt_posix.endswith(r_path))
            or (r_path and r_path.endswith(parent_and_name))
            or r_run_id == ckpt_path.parent.name
        ):
            matches.append({"run_id": r_run_id, "path": r_path, "sha256": r_sha})

    # If multiple runs share the filename (e.g., best_ckpt.pt), disambiguate by parent folder / run_id
    if len(matches) > 1:
        narrowed = [r for r in matches if r["run_id"] == ckpt_path.parent.name]
        if narrowed:
            matches = narrowed

    if matches:
        expected = matches[0]["sha256"].strip()
        if actual != expected:
            raise ValueError(
                f"SHA-256 MISMATCH for {parent_and_name}!\n"
                f"  Expected: {expected}\n"
                f"  Actual:   {actual}"
            )
        print(f"[OK] SHA-256 verified for {parent_and_name}: {actual[:16]}...")
        return

    print(f"[WARN] {parent_and_name} not listed in {csv_path}. Computed SHA-256: {actual}")


def build_model_from_checkpoint(
    ckpt: Dict,
    model_type_override: Optional[str] = None,
    latent_dim_override: Optional[int] = None,
) -> Tuple[torch.nn.Module, str]:
    """Instantiate the model architecture from checkpoint metadata or CLI overrides."""
    state = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt.get("state_dict")
    if state is None:
        raise KeyError("Checkpoint missing 'model_state_dict', 'model', and 'state_dict' keys.")

    model_type = model_type_override or ckpt.get("model_type")
    if model_type is None:
        if isinstance(state, dict) and any("fc_mu" in k or "fc_logvar" in k for k in state.keys()):
            run_id_l = str(ckpt.get("run_id", "")).lower()
            model_type = "vaegan" if ("vaegan" in run_id_l or "init_ckpt" in ckpt) else "vae"
        else:
            model_type = "autoencoder"

    kwargs = dict(ckpt.get("model_kwargs", {}))

    if latent_dim_override is not None:
        kwargs["latent_dim"] = latent_dim_override
    elif "latent_dim" not in kwargs:
        if "latent_dim" in ckpt:
            kwargs["latent_dim"] = ckpt["latent_dim"]
        elif isinstance(ckpt.get("config"), dict) and "latent_dim" in ckpt["config"]:
            kwargs["latent_dim"] = ckpt["config"]["latent_dim"]

    if model_type == "autoencoder":
        model = ConvAutoencoder(**kwargs)
    elif model_type in ("vae", "vaegan", "vaegan_generator"):
        latent_dim = kwargs.get("latent_dim")
        if latent_dim is None and "encoder.fc_mu.weight" in state:
            latent_dim = int(state["encoder.fc_mu.weight"].shape[0])
        latent_dim = int(latent_dim if latent_dim is not None else 128)
        channels = (
            kwargs.get("channels")
            or ckpt.get("channels")
            or (ckpt.get("config", {}).get("channels") if isinstance(ckpt.get("config"), dict) else None)
            or (32, 64, 128)
        )
        model = ConvVAE(latent_dim=latent_dim, channels=tuple(channels))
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
    elif model_type in ("m2_classifier", "m2_step5_classifier"):
        arch = kwargs.pop("arch", None) or ckpt.get("extra", {}).get("arch")
        if arch is None:
            raise KeyError(f"{model_type} checkpoint missing 'arch' in model_kwargs/extra.")
        model = build_m2_classifier(arch, **kwargs)
    else:
        raise ValueError(f"Unsupported model_type in checkpoint: {model_type}")

    model.load_state_dict(state)
    return model, model_type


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
        batch_mse = F.mse_loss(recon, imgs, reduction="mean").item()
        total_mse += batch_mse * imgs.size(0)
        total_samples += imgs.size(0)
    elapsed = time.perf_counter() - t0
    mse = total_mse / total_samples
    psnr_db = 10.0 * math.log10(1.0 / max(mse, 1e-12))

    return {
        "recon_mse": round(mse, 6),
        "psnr_db": round(psnr_db, 4),
        "num_samples": total_samples,
        "inference_ms_per_img": round((elapsed / total_samples) * 1000.0, 4),
    }


@torch.no_grad()
def evaluate_classifier(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    preprocess_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_targets = []

    t0 = time.perf_counter()
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        if preprocess_fn is not None:
            imgs = preprocess_fn(imgs)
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
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--model-type",
        choices=[
            "autoencoder",
            "vae",
            "vaegan",
            "vaegan_generator",
            "encoder_classifier",
            "resnet18",
            "m2_classifier",
            "m2_step5_classifier",
        ],
        default=None,
    )
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--skip-hash-check", action="store_true")
    args = parser.parse_args()

    if not args.skip_hash_check:
        verify_checkpoint_hash(args.checkpoint, args.checkpoints_csv)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.data is not None:
        cfg["data"]["dataset_npz_path"] = str(args.data)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model, model_type = build_model_from_checkpoint(
        ckpt,
        model_type_override=args.model_type,
        latent_dim_override=args.latent_dim,
    )
    model = model.to(device)
    is_recon = model_type in ("autoencoder", "vae", "vaegan", "vaegan_generator")
    preprocess_fn = None
    if model_type == "resnet18":
        normalize = False
        input_size = int(
            ckpt.get("model_kwargs", {}).get("input_size")
            or ckpt.get("extra", {}).get("input_size")
            or 224
        )
        mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        def preprocess_fn(x: torch.Tensor) -> torch.Tensor:
            if x.shape[-2] != input_size or x.shape[-1] != input_size:
                x = F.interpolate(x, size=(input_size, input_size), mode="bilinear", align_corners=False)
            return (x - mean_t) / std_t
    else:
        default_normalize = model_type not in (
            "autoencoder",
            "vae",
            "vaegan",
            "vaegan_generator",
            "encoder_classifier",
        )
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
        if is_recon
        else evaluate_classifier(model, loader, device, preprocess_fn=preprocess_fn)
    )
    print(f"=== Evaluation ({args.split.upper()}) — {args.checkpoint.name} ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()