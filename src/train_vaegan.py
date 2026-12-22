"""Alternating VAE-GAN training script for Milestone 2 Step 4 (Khalifa).

Strictly follows Milestone 2 rules:
  * Built on Team T05's carried-over M1 Convolutional VAE (vae_run5_beta4, d=128, beta=4.0).
  * From-scratch CNN Discriminator (ConvDiscriminator, ~2.76M params).
  * STRICT PROHIBITION: NO pretrained network in any loss (no VGG, no LPIPS).
  * Loads ONLY TRAIN and VAL splits from dataset_64x64.npz (never touches TEST).
  * Alternating updates:
      - Turn 1 (Discriminator): distinguish real TRAIN images (target 1 - label_smoothing)
        from detached decoder outputs (target 0.0).
      - Turn 2 (Generator = Encoder + Decoder): freeze D, minimize
        recon_sse + beta * kl + lambda_eff * BCEWithLogits(D(recon), 1.0), unfreeze D.
  * Logs EVERY run (including failed runs) to results/runs/vaegan_<run_id>.json.
  * Discards discriminator when saving final generator checkpoint and appends its
    SHA-256 to results/checkpoints.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from src.models.discriminator import ConvDiscriminator, count_trainable_params
from src.models.vae import ConvVAE, vae_elbo_loss
from src.train_vae import (
    git_commit,
    load_split,
    now_iso,
    save_atomic,
    sha256_file,
    to_float,
    write_json_atomic,
)


def set_requires_grad(module: nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(flag)


def vaegan_step(
    vae: ConvVAE,
    disc: ConvDiscriminator,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    x_real: torch.Tensor,
    beta: float = 4.0,
    lambda_adv: float = 5.0,
    label_smoothing: float = 0.1,
) -> Dict[str, float]:
    """Perform one alternating VAE-GAN optimization step (Turn 1: D, Turn 2: G).

    Guarantees:
      * During Turn 1, only D parameters receive gradients and update.
      * During Turn 2, D parameters are frozen (requires_grad=False) so gradients
        flow through D back to the decoder & encoder without updating D.
    """
    bce = nn.BCEWithLogitsLoss()
    bs = x_real.size(0)
    real_target = torch.full((bs, 1), 1.0 - label_smoothing, device=x_real.device, dtype=x_real.dtype)
    fake_target = torch.zeros((bs, 1), device=x_real.device, dtype=x_real.dtype)
    gen_target = torch.ones((bs, 1), device=x_real.device, dtype=x_real.dtype)

    # ------------------------------------------------------------------
    # Turn 1: Discriminator update (VAE completely detached / frozen)
    # ------------------------------------------------------------------
    set_requires_grad(disc, True)
    opt_d.zero_grad(set_to_none=True)

    with torch.no_grad():
        out_det = vae(x_real, sample=True)
        x_fake_det = out_det["recon"].detach()

    logits_real = disc(x_real)
    logits_fake = disc(x_fake_det)
    d_loss_real = bce(logits_real, real_target)
    d_loss_fake = bce(logits_fake, fake_target)
    d_loss = 0.5 * (d_loss_real + d_loss_fake)
    d_loss.backward()
    opt_d.step()

    with torch.no_grad():
        d_real_prob = torch.sigmoid(logits_real).mean().item()
        d_fake_prob = torch.sigmoid(logits_fake).mean().item()

    # ------------------------------------------------------------------
    # Turn 2: Generator (Encoder + Decoder) update (D frozen)
    # ------------------------------------------------------------------
    set_requires_grad(disc, False)
    opt_g.zero_grad(set_to_none=True)

    out = vae(x_real, sample=True)
    recon = out["recon"]
    mu = out["mu"]
    logvar = out["logvar"]

    elbo = vae_elbo_loss(recon, x_real, mu, logvar, beta=beta)
    logits_fake_for_g = disc(recon)
    adv_loss = bce(logits_fake_for_g, gen_target)
    g_loss = elbo["loss"] + lambda_adv * adv_loss
    g_loss.backward()
    opt_g.step()

    set_requires_grad(disc, True)

    return {
        "d_loss": float(d_loss.item()),
        "d_loss_real": float(d_loss_real.item()),
        "d_loss_fake": float(d_loss_fake.item()),
        "d_real_prob": float(d_real_prob),
        "d_fake_prob": float(d_fake_prob),
        "g_loss": float(g_loss.item()),
        "recon_sse": float(elbo["recon_sse"].item()),
        "recon_mse": float(elbo["recon_mse"].item()),
        "kl": float(elbo["kl"].item()),
        "adv_loss": float(adv_loss.item()),
    }


@torch.no_grad()
def evaluate_generator_val(
    vae: ConvVAE,
    x_va: torch.Tensor,
    device: str,
    bs: int = 256,
) -> Dict[str, float]:
    """Evaluate deterministic (mu) reconstruction error on VAL in [0, 1]."""
    vae.eval()
    n = len(x_va)
    se_sum = 0.0
    ae_sum = 0.0
    n_elems = 0
    for i in range(0, n, bs):
        x = to_float(x_va[i : i + bs], device)
        out = vae(x, sample=False)
        diff = out["recon"] - x
        se_sum += float(diff.pow(2).sum().item())
        ae_sum += float(diff.abs().sum().item())
        n_elems += diff.numel()
    mse = se_sum / n_elems
    mae = ae_sum / n_elems
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return {"val_mse": mse, "val_mae": mae, "val_psnr_db": psnr}


def append_checkpoint_csv(
    csv_path: Path,
    run_id: str,
    ckpt_path: Path,
    sha: str,
    role: str,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["run_id", "role", "path", "sha256", "timestamp_utc"])
        w.writerow([run_id, role, str(ckpt_path), sha, now_iso()])


def load_m1_vae(init_ckpt: str | Path, device: str) -> tuple[ConvVAE, int, float]:
    ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
    state = (
        ckpt.get("model")
        or ckpt.get("model_state_dict")
        or ckpt.get("state_dict")
        or ckpt
    )
    cfg = ckpt.get("config", {}) if isinstance(ckpt.get("config"), dict) else {}
    latent_dim = int(ckpt.get("latent_dim", cfg.get("latent_dim", 128)))
    beta = float(ckpt.get("beta", cfg.get("beta", 4.0)))
    channels = tuple(ckpt.get("channels", cfg.get("channels", (32, 64, 128))))
    vae = ConvVAE(latent_dim=latent_dim, channels=channels).to(device)
    vae.load_state_dict(state)
    return vae, latent_dim, beta


def classify_run_status(history: List[Dict[str, float]], initial_val_mse: float) -> tuple[str, str]:
    """Detect common GAN failure modes for audit logging."""
    final = history[-1]
    if any(not math.isfinite(h["d_loss"]) or not math.isfinite(h["g_loss"]) for h in history):
        return "failed", "non_finite_loss"
    if final["d_loss"] < 0.05 and (final["d_real_prob"] > 0.98 and final["d_fake_prob"] < 0.02):
        return "failed", "early_discriminator_dominance"
    if final["val_mse"] > 2.0 * initial_val_mse:
        return "failed", "reconstruction_collapse"
    if final["val_mse"] > 1.15 * initial_val_mse:
        if any(h["g_loss"] > 700.0 for h in history):
            return "failed", "high_lambda_adversarial_instability_and_recon_degradation"
        return "failed", "discriminator_dominance_and_recon_degradation"
    return "stable", "healthy_adversarial_balance"


def train_vaegan(args: argparse.Namespace) -> Dict[str, Any]:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    x_tr, _y_tr, x_va, _y_va = load_split(args.dataset)
    vae, latent_dim, ckpt_beta = load_m1_vae(args.init_ckpt, device)
    beta = args.beta if args.beta is not None else ckpt_beta

    disc = ConvDiscriminator(
        in_channels=3,
        use_spectral_norm=args.spectral_norm,
        use_batchnorm=not args.spectral_norm,
    ).to(device)

    opt_g = torch.optim.Adam(vae.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999))

    init_metrics = evaluate_generator_val(vae, x_va, device)
    print(
        f"[{args.run_id}] device={device} init_val_mse={init_metrics['val_mse']:.6f} "
        f"init_val_psnr={init_metrics['val_psnr_db']:.2f}dB "
        f"disc_params={count_trainable_params(disc):,} sn={args.spectral_norm} "
        f"ls={args.label_smoothing} lr_g={args.lr_g} lr_d={args.lr_d} lambda={args.lambda_adv}"
    )

    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()
    n_tr = len(x_tr)
    gen_perm = torch.Generator().manual_seed(args.seed)

    for epoch in range(1, args.epochs + 1):
        vae.train()
        disc.train()
        if args.adv_warmup_epochs > 0:
            lambda_eff = args.lambda_adv * min(1.0, epoch / args.adv_warmup_epochs)
        else:
            lambda_eff = args.lambda_adv

        perm = torch.randperm(n_tr, generator=gen_perm)
        sums: Dict[str, float] = {}
        n_batches = 0

        for i in range(0, n_tr, args.batch_size):
            idx = perm[i : i + args.batch_size]
            if len(idx) < 2:
                continue
            x_real = to_float(x_tr[idx], device)
            stats = vaegan_step(
                vae=vae,
                disc=disc,
                opt_g=opt_g,
                opt_d=opt_d,
                x_real=x_real,
                beta=beta,
                lambda_adv=lambda_eff,
                label_smoothing=args.label_smoothing,
            )
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v
            n_batches += 1

        epoch_stats = {k: v / max(n_batches, 1) for k, v in sums.items()}
        val_stats = evaluate_generator_val(vae, x_va, device)
        row = {
            "epoch": epoch,
            "lambda_eff": float(lambda_eff),
            **epoch_stats,
            **val_stats,
        }
        history.append(row)
        print(
            f"  ep {epoch:02d}/{args.epochs:02d} lam={lambda_eff:.2f} "
            f"d_loss={row['d_loss']:.4f} (P_r={row['d_real_prob']:.3f}, P_f={row['d_fake_prob']:.3f}) "
            f"g_loss={row['g_loss']:.1f} recon_mse={row['recon_mse']:.5f} kl={row['kl']:.2f} "
            f"val_mse={row['val_mse']:.5f} val_psnr={row['val_psnr_db']:.2f}dB"
        )

    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    )
    status, status_reason = classify_run_status(history, init_metrics["val_mse"])

    out_dir = Path("checkpoints/vaegan") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_ckpt_path = out_dir / "vaegan_generator.pt"
    if args.save_generator:
        # Discard discriminator; save only VAE-GAN encoder + decoder.
        save_atomic(
            {
                "run_id": args.run_id,
                "model_state_dict": vae.state_dict(),
                "latent_dim": latent_dim,
                "beta": beta,
                "channels": [32, 64, 128],
                "init_ckpt": str(args.init_ckpt),
                "status": status,
            },
            gen_ckpt_path,
        )
        gen_sha = sha256_file(gen_ckpt_path)
        append_checkpoint_csv(
            Path("results/checkpoints.csv"),
            run_id=f"vaegan_{args.run_id}",
            ckpt_path=gen_ckpt_path,
            sha=gen_sha,
            role="vaegan_generator_no_disc",
        )
    else:
        gen_sha = None

    run_record = {
        "run_id": f"vaegan_{args.run_id}",
        "task": "m2_step4_vaegan",
        "author": "Abdulrhman M. Abdulkhalek (Khalifa)",
        "timestamp_utc": now_iso(),
        "git_commit": git_commit(),
        "status": status,
        "status_reason": status_reason,
        "config": {
            "init_ckpt": str(args.init_ckpt),
            "dataset": str(args.dataset),
            "latent_dim": latent_dim,
            "beta": beta,
            "lambda_adv": args.lambda_adv,
            "adv_warmup_epochs": args.adv_warmup_epochs,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_g": args.lr_g,
            "lr_d": args.lr_d,
            "spectral_norm": args.spectral_norm,
            "label_smoothing": args.label_smoothing,
            "seed": args.seed,
            "pretrained_loss_used": False,
        },
        "params": {
            "vae_generator": count_trainable_params(vae),
            "discriminator": count_trainable_params(disc),
        },
        "init_val_metrics": init_metrics,
        "final_val_metrics": {
            "val_mse": history[-1]["val_mse"],
            "val_mae": history[-1]["val_mae"],
            "val_psnr_db": history[-1]["val_psnr_db"],
        },
        "training_time_sec": round(elapsed_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "generator_ckpt": str(gen_ckpt_path) if args.save_generator else None,
        "generator_sha256": gen_sha,
        "history": history,
    }

    runs_dir = Path("results/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    json_path = runs_dir / f"vaegan_{args.run_id}.json"
    write_json_atomic(run_record, json_path)
    print(
        f"[{args.run_id}] DONE status={status} ({status_reason}) "
        f"time={elapsed_sec:.1f}s vram={peak_vram_mb:.1f}MB -> {json_path}"
    )
    return run_record


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Milestone 2 Step 4 VAE-GAN (from-scratch D).")
    p.add_argument("--run-id", required=True)
    p.add_argument("--init-ckpt", default="checkpoints/vae/vae_run5_beta4/last_ckpt.pt")
    p.add_argument("--dataset", default="data/dataset_64x64.npz")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr-g", type=float, default=2e-4)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--lambda-adv", type=float, default=5.0)
    p.add_argument("--adv-warmup-epochs", type=int, default=5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--spectral-norm", dest="spectral_norm", action="store_true", default=True)
    p.add_argument("--no-spectral-norm", dest="spectral_norm", action="store_false")
    p.add_argument("--save-generator", dest="save_generator", action="store_true", default=True)
    p.add_argument("--no-save-generator", dest="save_generator", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    return p


if __name__ == "__main__":
    train_vaegan(build_parser().parse_args())
