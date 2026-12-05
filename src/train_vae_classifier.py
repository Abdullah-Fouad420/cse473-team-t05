"""Step 4 (VAE Track): Downstream classifiers with exact parity to Team T05 Step 4A/4B.

Runs:
  * vae_c1a (Frozen Linear Probe): 6 trials at 100% + 3 seeds (42, 123, 456) at 10%
  * vae_c1b (Frozen MLP Probe):    6 trials at 100%
  * vae_c2  (Fine-Tuned Encoder):  6 trials at 100% + 3 seeds (42, 123, 456) at 10%

Enforces locked parity contract:
  * normalize=False ([0, 1] inputs)
  * RandomCrop(64, padding=4, reflect) + RandomHorizontalFlip(0.5) for finetune
  * batch_size=128, max_steps=3000, eval_every_steps=100, early_stop_patience=5 on VAL Macro-F1
  * Zero TEST leakage during training/selection; ONE final TEST evaluation per winner.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.analysis.aggregate_tables import (
    compute_macro_f1,
    is_significant_3seed,
    mean_and_sample_sd,
)
from src.analysis.confusion_matrix import (
    DEFAULT_T05_CLASSES,
    build_confusion_matrix,
    find_most_confused_pair,
)
from src.data.dataset import ImageNetSubsetDataset, build_transforms, get_dataloaders
from src.models.autoencoder import count_trainable_params
from src.models.classifiers import EncoderClassifier, LinearProbe, MLPProbe
from src.models.vae import ConvVAE, VAEFeatureEncoder
from src.train_classifier import build_train_val_loaders, evaluate_model, set_seed

C1A_TRIALS = [
    {"run_id": "vae_c1a_lin_100_lr1e-2_wd1e-4", "lr": 1e-2, "weight_decay": 1e-4},
    {"run_id": "vae_c1a_lin_100_lr3e-3_wd1e-4", "lr": 3e-3, "weight_decay": 1e-4},
    {"run_id": "vae_c1a_lin_100_lr1e-3_wd1e-4", "lr": 1e-3, "weight_decay": 1e-4},
    {"run_id": "vae_c1a_lin_100_lr3e-4_wd1e-4", "lr": 3e-4, "weight_decay": 1e-4},
    {"run_id": "vae_c1a_lin_100_lr1e-3_wd0", "lr": 1e-3, "weight_decay": 0.0},
    {"run_id": "vae_c1a_lin_100_lr1e-3_wd1e-2", "lr": 1e-3, "weight_decay": 1e-2},
]

C1B_TRIALS = [
    {"run_id": "vae_c1b_mlp_100_h128_lr1e-3_d0.0", "hidden_dim": 128, "lr": 1e-3, "dropout": 0.0},
    {"run_id": "vae_c1b_mlp_100_h128_lr1e-3_d0.2", "hidden_dim": 128, "lr": 1e-3, "dropout": 0.2},
    {"run_id": "vae_c1b_mlp_100_h128_lr1e-3_d0.4", "hidden_dim": 128, "lr": 1e-3, "dropout": 0.4},
    {"run_id": "vae_c1b_mlp_100_h256_lr1e-3_d0.2", "hidden_dim": 256, "lr": 1e-3, "dropout": 0.2},
    {"run_id": "vae_c1b_mlp_100_h256_lr1e-3_d0.4", "hidden_dim": 256, "lr": 1e-3, "dropout": 0.4},
    {"run_id": "vae_c1b_mlp_100_h128_lr3e-3_d0.2", "hidden_dim": 128, "lr": 3e-3, "dropout": 0.2},
]

C2_TRIALS = [
    {"run_id": "vae_c2_ft_100_lr1e-3_m1.0_wd1e-4", "lr": 1e-3, "encoder_lr_mult": 1.0, "weight_decay": 1e-4},
    {"run_id": "vae_c2_ft_100_lr1e-3_m0.1_wd1e-4", "lr": 1e-3, "encoder_lr_mult": 0.1, "weight_decay": 1e-4},
    {"run_id": "vae_c2_ft_100_lr1e-3_m0.5_wd1e-4", "lr": 1e-3, "encoder_lr_mult": 0.5, "weight_decay": 1e-4},
    {"run_id": "vae_c2_ft_100_lr3e-4_m1.0_wd1e-4", "lr": 3e-4, "encoder_lr_mult": 1.0, "weight_decay": 1e-4},
    {"run_id": "vae_c2_ft_100_lr3e-4_m0.1_wd1e-4", "lr": 3e-4, "encoder_lr_mult": 0.1, "weight_decay": 1e-4},
    {"run_id": "vae_c2_ft_100_lr1e-3_m0.5_wd1e-3", "lr": 1e-3, "encoder_lr_mult": 0.5, "weight_decay": 1e-3},
]


def load_vae_feature_encoder(vae_ckpt_path: Path) -> Tuple[VAEFeatureEncoder, int, Tuple[int, ...]]:
    state = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    latent_dim = int(cfg.get("latent_dim", 128))
    channels = tuple(int(c) for c in cfg.get("channels", (32, 64, 128)))
    vae = ConvVAE(latent_dim=latent_dim, channels=channels)
    vae.load_state_dict(state["model"])
    return VAEFeatureEncoder(vae.encoder), latent_dim, channels


@torch.no_grad()
def _encode_dataset(encoder: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    encoder.eval()
    zs, ys = [], []
    for imgs, y in loader:
        zs.append(encoder(imgs.to(device, non_blocking=True)).cpu())
        ys.append(y.cpu())
    return torch.cat(zs, dim=0), torch.cat(ys, dim=0)


def train_single_vae_classifier(
    run_id: str,
    mode: str,
    vae_ckpt: Path,
    cfg: Dict[str, Any],
    label_fraction: float = 1.0,
    seed: int = 42,
    lr: float = 1e-3,
    encoder_lr_mult: float = 1.0,
    weight_decay: float = 1e-4,
    dropout: float = 0.0,
    hidden_dim: int = 128,
    ckpt_dir: Path = Path("checkpoints/vae_cls"),
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed, device)
    is_frozen = mode in ("frozen_linear", "frozen_mlp")

    encoder, latent_dim, channels = load_vae_feature_encoder(vae_ckpt)
    encoder = encoder.to(device)
    head: nn.Module = (
        LinearProbe(latent_dim, 10)
        if mode in ("frozen_linear", "finetune")
        else MLPProbe(latent_dim, hidden_dim, 10, dropout=dropout)
    ).to(device)

    clf_cfg = cfg.get("classifier", {})
    batch_size = int(clf_cfg.get("batch_size", 128))
    max_steps = int(clf_cfg.get("max_steps", 3000))
    eval_every = int(clf_cfg.get("eval_every_steps", 100))
    patience = int(clf_cfg.get("early_stop_patience", 5))

    if is_frozen:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False
        raw_tr, raw_va, n_tr, n_va = build_train_val_loaders(
            cfg, label_fraction, batch_size, augment_train=False, seed=seed, num_workers=0, shuffle_train=False
        )
        z_tr, y_tr = _encode_dataset(encoder, raw_tr, device)
        z_va, y_va = _encode_dataset(encoder, raw_va, device)
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(TensorDataset(z_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)
        val_loader = DataLoader(TensorDataset(z_va, y_va), batch_size=batch_size, shuffle=False)
        train_module: nn.Module = head
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        for p in encoder.parameters():
            p.requires_grad = True
        train_loader, val_loader, n_tr, n_va = build_train_val_loaders(
            cfg, label_fraction, batch_size, augment_train=True, seed=seed, num_workers=0, shuffle_train=True
        )
        train_module = EncoderClassifier(encoder, head).to(device)
        opt = torch.optim.AdamW(
            [
                {"params": list(train_module.encoder.parameters()), "lr": lr * encoder_lr_mult},
                {"params": list(train_module.head.parameters()), "lr": lr},
            ],
            lr=lr,
            weight_decay=weight_decay,
        )

    trainable_params = count_trainable_params(train_module)
    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in head.parameters())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    step = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_step = 0
    best_state = None
    no_improve = 0
    train_iter = iter(train_loader)

    while step < max_steps:
        try:
            bx, by = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            bx, by = next(train_iter)
        bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
        if is_frozen:
            encoder.eval()
        train_module.train()
        loss = F.cross_entropy(train_module(bx), by)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1

        if (step % eval_every == 0) or (step == max_steps):
            m = evaluate_model(train_module, val_loader, device)
            if m["val_macro_f1"] > best_val_f1 + 1e-5:
                best_val_f1 = m["val_macro_f1"]
                best_val_acc = m["val_acc"]
                best_step = step
                best_state = copy.deepcopy(train_module.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    train_time_s = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (2**20) if device.type == "cuda" else 0.0

    if best_state is not None:
        train_module.load_state_dict(best_state)

    full_model = EncoderClassifier(encoder, head).to(device)
    run_ckpt = ckpt_dir / run_id / "best_ckpt.pt"
    run_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": full_model.state_dict(),
            "latent_dim": latent_dim,
            "head_type": "linear" if mode != "frozen_mlp" else "mlp",
            "hidden_dim": hidden_dim,
        },
        run_ckpt,
    )

    return {
        "run_id": run_id,
        "mode": mode,
        "label_fraction": label_fraction,
        "seed": seed,
        "lr": lr,
        "weight_decay": weight_decay,
        "encoder_lr_mult": encoder_lr_mult if not is_frozen else 0.0,
        "hidden_dim": hidden_dim if mode == "frozen_mlp" else None,
        "dropout": dropout if mode == "frozen_mlp" else 0.0,
        "best_step": best_step,
        "steps_executed": step,
        "val_acc": round(100.0 * best_val_acc, 2),
        "val_macro_f1": round(100.0 * best_val_f1, 2),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_time_s": round(train_time_s, 2),
        "peak_gpu_mb": round(peak_mb, 1),
        "ckpt_path": str(run_ckpt),
    }


@torch.no_grad()
def evaluate_on_test(
    ckpt_path: Path,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """ONE final TEST evaluation for a winning checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    latent_dim = int(ckpt["latent_dim"])
    head_type = ckpt["head_type"]
    encoder = VAEFeatureEncoder(
        ConvVAE(latent_dim=latent_dim, channels=(32, 64, 128)).encoder
    )
    head = (
        LinearProbe(latent_dim, 10)
        if head_type == "linear"
        else MLPProbe(latent_dim, int(ckpt["hidden_dim"]), 10)
    )
    model = EncoderClassifier(encoder, head).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loaders = get_dataloaders(cfg, label_fraction=1.0, batch_size=128, augment_train=False, normalize=False, num_workers=0)
    test_loader = loaders["test"]

    preds, targets = [], []
    t0 = time.perf_counter()
    for imgs, y in test_loader:
        logits = model(imgs.to(device, non_blocking=True))
        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())
    elapsed = time.perf_counter() - t0

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    return {
        "test_acc": round(100.0 * float((y_pred == y_true).mean()), 2),
        "test_macro_f1": round(100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 2),
        "inference_ms_per_img": round((elapsed / len(y_true)) * 1000.0, 4),
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }


def run_all_vae_classifiers(
    data_path: str | Path = "data/dataset_64x64.npz",
    vae_sel_path: str | Path = "results/vae/vae_selection.json",
    base_cfg_path: str | Path = "configs/base.yaml",
    out_dir: str | Path = "results/vae",
) -> Dict[str, Any]:
    with open(vae_sel_path, "r", encoding="utf-8") as f:
        vae_sel = json.load(f)
    vae_ckpt = Path(vae_sel["checkpoint_path"])

    with open(base_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["dataset_npz_path"] = str(data_path)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. 100% label trials
    c1a_trials = [
        train_single_vae_classifier(t["run_id"], "frozen_linear", vae_ckpt, cfg, 1.0, 42, lr=t["lr"], weight_decay=t["weight_decay"])
        for t in C1A_TRIALS
    ]
    c1a_win = max(c1a_trials, key=lambda r: r["val_macro_f1"])

    c1b_trials = [
        train_single_vae_classifier(t["run_id"], "frozen_mlp", vae_ckpt, cfg, 1.0, 42, lr=t["lr"], hidden_dim=t["hidden_dim"], dropout=t["dropout"])
        for t in C1B_TRIALS
    ]
    c1b_win = max(c1b_trials, key=lambda r: r["val_macro_f1"])

    c2_trials = [
        train_single_vae_classifier(t["run_id"], "finetune", vae_ckpt, cfg, 1.0, 42, lr=t["lr"], encoder_lr_mult=t["encoder_lr_mult"], weight_decay=t["weight_decay"])
        for t in C2_TRIALS
    ]
    c2_win = max(c2_trials, key=lambda r: r["val_macro_f1"])

    # 2. 10% label 3-seed runs reusing 100% winner hyperparameters
    seeds = [42, 123, 456]
    c1a_10pct = [
        train_single_vae_classifier(f"vae_c1a_lin_10pct_s{s}", "frozen_linear", vae_ckpt, cfg, 0.1, s, lr=c1a_win["lr"], weight_decay=c1a_win["weight_decay"])
        for s in seeds
    ]
    c2_10pct = [
        train_single_vae_classifier(f"vae_c2_ft_10pct_s{s}", "finetune", vae_ckpt, cfg, 0.1, s, lr=c2_win["lr"], encoder_lr_mult=c2_win["encoder_lr_mult"], weight_decay=c2_win["weight_decay"])
        for s in seeds
    ]

    # 3. ONE final TEST evaluation for winners only
    for r in [c1a_win, c1b_win, c2_win, *c1a_10pct, *c2_10pct]:
        t_res = evaluate_on_test(Path(r["ckpt_path"]), cfg)
        r["test_acc"] = t_res["test_acc"]
        r["test_macro_f1"] = t_res["test_macro_f1"]
        r["inference_ms_per_img"] = t_res["inference_ms_per_img"]
        if r["run_id"] == c2_win["run_id"]:
            c2_test_preds = t_res

    # Best non-pretrained VAE classifier by VAL Macro-F1 -> confusion matrix
    best_vae_cls = max([c1a_win, c1b_win, c2_win], key=lambda r: r["val_macro_f1"])
    best_test = c2_test_preds if best_vae_cls["run_id"] == c2_win["run_id"] else evaluate_on_test(Path(best_vae_cls["ckpt_path"]), cfg)
    cm = build_confusion_matrix(best_test["y_true"], best_test["y_pred"], num_classes=10)
    confused = find_most_confused_pair(cm, DEFAULT_T05_CLASSES)
    _, per_class_f1_raw = compute_macro_f1(best_test["y_true"], best_test["y_pred"], num_classes=10)
    per_class_f1 = {DEFAULT_T05_CLASSES[c]: round(100.0 * v, 2) for c, v in per_class_f1_raw.items()}

    with open(out_path / "step4_vae_confusion_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_run_id": best_vae_cls["run_id"],
                "val_macro_f1": best_vae_cls["val_macro_f1"],
                "test_top1_acc": best_test["test_acc"],
                "test_macro_f1": best_test["test_macro_f1"],
                "per_class_f1": per_class_f1,
                "confusion_matrix": cm,
                "confused_pair": confused,
            },
            f,
            indent=2,
        )

    # Aggregate 10% 3-seed stats
    def _agg10(runs: List[dict]) -> Dict[str, Any]:
        va_m, va_s = mean_and_sample_sd([r["val_acc"] for r in runs])
        vf_m, vf_s = mean_and_sample_sd([r["val_macro_f1"] for r in runs])
        ta_m, ta_s = mean_and_sample_sd([r["test_acc"] for r in runs])
        tf_m, tf_s = mean_and_sample_sd([r["test_macro_f1"] for r in runs])
        return {
            "val_acc_mean": round(va_m, 2), "val_acc_sd": round(va_s, 2),
            "val_f1_mean": round(vf_m, 2), "val_f1_sd": round(vf_s, 2),
            "test_acc_mean": round(ta_m, 2), "test_acc_sd": round(ta_s, 2),
            "test_f1_mean": round(tf_m, 2), "test_f1_sd": round(tf_s, 2),
        }

    summary = {
        "backbone": vae_sel["winner_run_id"],
        "winners_100pct": {"vae_c1a": c1a_win, "vae_c1b": c1b_win, "vae_c2": c2_win},
        "runs_10pct": {
            "vae_c1a": {"runs": c1a_10pct, "agg": _agg10(c1a_10pct)},
            "vae_c2": {"runs": c2_10pct, "agg": _agg10(c2_10pct)},
        },
        "all_trials": {"vae_c1a": c1a_trials, "vae_c1b": c1b_trials, "vae_c2": c2_trials},
    }
    with open(out_path / "step4_vae_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"=== VAE Step 4 Done: c1a TEST F1={c1a_win['test_macro_f1']}%, c1b={c1b_win['test_macro_f1']}%, c2={c2_win['test_macro_f1']}% ===")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/dataset_64x64.npz")
    p.add_argument("--vae-sel", default="results/vae/vae_selection.json")
    p.add_argument("--base-cfg", default="configs/base.yaml")
    p.add_argument("--out-dir", default="results/vae")
    args = p.parse_args()
    run_all_vae_classifiers(args.data, args.vae_sel, args.base_cfg, args.out_dir)


if __name__ == "__main__":
    main()
