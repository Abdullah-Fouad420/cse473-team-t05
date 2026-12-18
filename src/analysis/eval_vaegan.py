"""Evaluation and plotting for Milestone 2 Step 4 (VAE vs. VAE-GAN, Khalifa).

Generates:
  * Fig. 7: results/figures/fig7_vaegan_discriminator_curves.png
            (D/G loss curves and P(real)/P(fake) for stable vs. failed runs)
  * Fig. 5: results/figures/fig5_val_rebuilds_vae_vs_vaegan.png
            (Side-by-side VAL reconstructions: Original vs. M1 VAE vs. VAE-GAN)
  * Fig. 4: results/figures/fig4_class_samples_vae_vs_vaegan.png
            (Class-conditional generated samples across all 10 classes from both generators,
             using per-class Gaussians with Ledoit-Wolf shrinkage fitted strictly on TRAIN mu)
  * Table 2.3: results/tables/table_2_3_vaegan_comparison.{csv,md}
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from src.models.vae import ConvVAE
from src.train_vae import load_split, to_float
from src.train_vaegan import evaluate_generator_val, load_m1_vae

CLASS_NAMES = [
    "box turtle",
    "peacock",
    "Leonberg",
    "Newfoundland",
    "howler monkey",
    "fire engine",
    "milk can",
    "snowplow",
    "toilet seat",
    "geyser",
]


@torch.no_grad()
def encode_mu(vae: ConvVAE, x_uint8: torch.Tensor, device: str, bs: int = 256) -> np.ndarray:
    """Encode images (no augmentation) into deterministic posterior means mu."""
    vae.eval()
    mus: List[np.ndarray] = []
    for i in range(0, len(x_uint8), bs):
        x = to_float(x_uint8[i : i + bs], device)
        mu, _logvar = vae.encode_params(x)
        mus.append(mu.cpu().numpy())
    return np.concatenate(mus, axis=0)


def fit_class_gaussians_ledoit_wolf(
    mu_tr: np.ndarray,
    y_tr: np.ndarray,
    num_classes: int = 10,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Fit per-class multivariate Gaussians using Ledoit-Wolf shrinkage covariance.

    Using Ledoit-Wolf shrinkage guarantees positive-definite covariance matrices
    at d=128 with ~1,151 codes/class (987 for milk can).
    """
    params: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for c in range(num_classes):
        zc = mu_tr[y_tr == c]
        lw = LedoitWolf().fit(zc)
        mean = lw.location_.astype(np.float64)
        cov = lw.covariance_.astype(np.float64)
        cov = cov + 1e-6 * np.eye(cov.shape[0])
        chol = np.linalg.cholesky(cov)
        params[c] = (mean, chol)
    return params


@torch.no_grad()
def sample_class_conditional(
    vae: ConvVAE,
    class_params: Dict[int, Tuple[np.ndarray, np.ndarray]],
    samples_per_class: int,
    device: str,
    seed: int = 42,
) -> np.ndarray:
    """Sample images via z = mu_c + L_c @ eps and decode. Shape: (10, N, 3, 64, 64)."""
    rng = np.random.default_rng(seed)
    all_imgs = []
    vae.eval()
    for c in range(10):
        mean, chol = class_params[c]
        eps = rng.standard_normal((samples_per_class, mean.shape[0]))
        z = (mean[None, :] + eps @ chol.T).astype(np.float32)
        z_t = torch.from_numpy(z).to(device)
        imgs = vae.decode(z_t).clamp(0.0, 1.0).cpu().numpy()
        all_imgs.append(imgs)
    return np.stack(all_imgs, axis=0)


def plot_fig7_discriminator_curves(run_paths: List[Tuple[str, Path, str]], out_path: Path) -> None:
    """Plot Fig. 7: D_loss, G_loss, P(real), and P(fake) across stable and failed runs."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    ax_d, ax_g, ax_pr, ax_pf = axes.flat

    for label, path, color in run_paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        hist = data["history"]
        ep = [h["epoch"] for h in hist]
        ls = "-" if data["status"] == "stable" else "--"
        lw = 2.4 if data["status"] == "stable" else 1.8
        full_label = f"{label} ({data['status']})"

        ax_d.plot(ep, [h["d_loss"] for h in hist], label=full_label, color=color, linestyle=ls, linewidth=lw)
        ax_g.plot(ep, [h["g_loss"] for h in hist], label=full_label, color=color, linestyle=ls, linewidth=lw)
        ax_pr.plot(ep, [h["d_real_prob"] for h in hist], label=full_label, color=color, linestyle=ls, linewidth=lw)
        ax_pf.plot(ep, [h["d_fake_prob"] for h in hist], label=full_label, color=color, linestyle=ls, linewidth=lw)

    ax_d.set_title("Discriminator Loss (D_loss)", fontweight="bold")
    ax_d.set_xlabel("Epoch")
    ax_d.set_ylabel("BCEWithLogits Loss")
    ax_d.axhline(0.693, color="#666666", linestyle=":", linewidth=1.0, label="ln(2) equilibrium")
    ax_d.grid(alpha=0.25)

    ax_g.set_title("Generator Loss (ELBO + λ · Adv)", fontweight="bold")
    ax_g.set_xlabel("Epoch")
    ax_g.set_ylabel("Total G Loss")
    ax_g.grid(alpha=0.25)

    ax_pr.set_title("Mean D(x_real) = P(real | real)", fontweight="bold")
    ax_pr.set_xlabel("Epoch")
    ax_pr.set_ylabel("Probability")
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.grid(alpha=0.25)

    ax_pf.set_title("Mean D(G(z)) = P(real | fake)", fontweight="bold")
    ax_pf.set_xlabel("Epoch")
    ax_pf.set_ylabel("Probability")
    ax_pf.set_ylim(-0.02, 1.05)
    ax_pf.grid(alpha=0.25)

    handles, labels = ax_d.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Figure 7: VAE-GAN Discriminator Training Curves (Stabilized vs. Failed Runs)",
        fontsize=13,
        fontweight="bold",
        color="#0F3557",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_fig5_val_rebuilds(
    vae: ConvVAE,
    vaegan: ConvVAE,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    device: str,
    out_path: Path,
) -> None:
    """Plot Fig. 5: One fixed VAL image per class — Original vs. M1 VAE vs. VAE-GAN."""
    indices = []
    for c in range(10):
        idx = int(torch.where(y_va == c)[0][0].item())
        indices.append(idx)

    x_sel = to_float(x_va[indices], device)
    vae.eval()
    vaegan.eval()
    r_vae = vae(x_sel, sample=False)["recon"].clamp(0.0, 1.0).cpu().numpy()
    r_gan = vaegan(x_sel, sample=False)["recon"].clamp(0.0, 1.0).cpu().numpy()
    orig = x_sel.cpu().numpy()

    fig, axes = plt.subplots(3, 10, figsize=(15, 5.2), dpi=160)
    row_titles = ["Original\n(VAL)", "M1 VAE\n(β=4.0)", "VAE-GAN\n(SN+TTUR)"]
    for col in range(10):
        for row, arr in enumerate((orig, r_vae, r_gan)):
            ax = axes[row, col]
            ax.imshow(arr[col].transpose(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(CLASS_NAMES[col], fontsize=8.5, fontweight="bold", color="#0F3557")
            if col == 0:
                ax.set_ylabel(row_titles[row], fontsize=9, fontweight="bold", color="#0F3557")

    fig.suptitle(
        "Figure 5: Side-by-Side VAL Reconstructions — Original vs. M1 VAE vs. VAE-GAN",
        fontsize=12.5,
        fontweight="bold",
        color="#0F3557",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_class_samples(
    samples_vae: np.ndarray,
    samples_gan: np.ndarray,
    out_path: Path,
) -> None:
    """Plot Fig. 4: Class-conditional samples across 10 classes (M1 VAE vs. VAE-GAN)."""
    k = samples_vae.shape[1]
    fig, axes = plt.subplots(10, k * 2 + 1, figsize=(14.5, 13.5), dpi=150)

    for c in range(10):
        for j in range(k):
            ax = axes[c, j]
            ax.imshow(samples_vae[c, j].transpose(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(CLASS_NAMES[c], fontsize=8.5, fontweight="bold", color="#0F3557", rotation=0, labelpad=48, va="center")
            if c == 0 and j == k // 2:
                ax.set_title("M1 VAE (TRAIN μ Gaussians)", fontsize=10, fontweight="bold", color="#0F3557", pad=8)

        # Spacer column
        ax_sp = axes[c, k]
        ax_sp.axis("off")

        for j in range(k):
            ax = axes[c, k + 1 + j]
            ax.imshow(samples_gan[c, j].transpose(1, 2, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0 and j == k // 2:
                ax.set_title("VAE-GAN (Refitted TRAIN μ Gaussians)", fontsize=10, fontweight="bold", color="#0F3557", pad=8)

    fig.suptitle(
        "Figure 4: Class-Conditional Generated Samples — M1 VAE vs. VAE-GAN (Ledoit-Wolf on TRAIN μ)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F3557",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_table_2_3(rows: List[Dict[str, object]], csv_path: Path, md_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "latent_dim",
        "val_mse_0_1",
        "val_mae_0_1",
        "val_psnr_db",
        "training_time_sec",
        "fid_5000",
        "classifier_agreement_pct",
        "notes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = [
        "# Table 2.3 — Generation Comparison: M1 VAE vs. Step 4 VAE-GAN",
        "",
        "| Model | Latent `d` | VAL MSE `[0,1]` | VAL MAE `[0,1]` | VAL PSNR (dB) | Train Time (s) | FID (5k) | Cls. Agreement | Notes |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['latent_dim']} | {r['val_mse_0_1']:.6f} | "
            f"{r['val_mae_0_1']:.6f} | {r['val_psnr_db']:.2f} | {r['training_time_sec']} | "
            f"{r['fid_5000']} | {r['classifier_agreement_pct']} | {r['notes']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_tr, y_tr, x_va, y_va = load_split("data/dataset_64x64.npz")

    vae_ckpt = "checkpoints/vae/vae_run5_beta4/last_ckpt.pt"
    vaegan_ckpt = "checkpoints/vaegan/stable_sn_ttur/vaegan_generator.pt"

    vae, d_vae, _b_vae = load_m1_vae(vae_ckpt, device)
    vaegan, d_gan, _b_gan = load_m1_vae(vaegan_ckpt, device)

    m_vae = evaluate_generator_val(vae, x_va, device)
    m_gan = evaluate_generator_val(vaegan, x_va, device)
    print("M1 VAE   :", m_vae)
    print("VAE-GAN  :", m_gan)

    # Fit per-class Ledoit-Wolf Gaussians strictly on TRAIN posterior means mu
    mu_tr_vae = encode_mu(vae, x_tr, device)
    mu_tr_gan = encode_mu(vaegan, x_tr, device)
    cls_vae = fit_class_gaussians_ledoit_wolf(mu_tr_vae, y_tr.numpy())
    cls_gan = fit_class_gaussians_ledoit_wolf(mu_tr_gan, y_tr.numpy())

    samples_vae = sample_class_conditional(vae, cls_vae, samples_per_class=4, device=device, seed=42)
    samples_gan = sample_class_conditional(vaegan, cls_gan, samples_per_class=4, device=device, seed=42)

    plot_fig7_discriminator_curves(
        [
            ("fail_d_dominance (no SN, lr_d=1e-3)", Path("results/runs/vaegan_fail_d_dominance.json"), "#D62728"),
            ("fail_high_lambda (no SN, λ=50)", Path("results/runs/vaegan_fail_high_lambda.json"), "#FF7F0E"),
            ("stable_sn_ttur (SN+LS+TTUR, λ=5)", Path("results/runs/vaegan_stable_sn_ttur.json"), "#0F3557"),
        ],
        Path("results/figures/fig7_vaegan_discriminator_curves.png"),
    )
    plot_fig5_val_rebuilds(
        vae, vaegan, x_va, y_va, device, Path("results/figures/fig5_val_rebuilds_vae_vs_vaegan.png")
    )
    plot_fig4_class_samples(
        samples_vae, samples_gan, Path("results/figures/fig4_class_samples_vae_vs_vaegan.png")
    )

    gan_json = json.loads(Path("results/runs/vaegan_stable_sn_ttur.json").read_text(encoding="utf-8"))
    rows = [
        {
            "model": "M1 ConvVAE (vae_run5_beta4, β=4.0)",
            "latent_dim": d_vae,
            "val_mse_0_1": round(m_vae["val_mse"], 6),
            "val_mae_0_1": round(m_vae["val_mae"], 6),
            "val_psnr_db": round(m_vae["val_psnr_db"], 2),
            "training_time_sec": "M1 baseline",
            "fid_5000": "pending Step 3 eval_gen.py",
            "classifier_agreement_pct": "pending Step 2 Best Classifier",
            "notes": "Carried-over M1 winner (no adversarial loss)",
        },
        {
            "model": "Step 4 VAE-GAN (stable_sn_ttur)",
            "latent_dim": d_gan,
            "val_mse_0_1": round(m_gan["val_mse"], 6),
            "val_mae_0_1": round(m_gan["val_mae"], 6),
            "val_psnr_db": round(m_gan["val_psnr_db"], 2),
            "training_time_sec": gan_json["training_time_sec"],
            "fid_5000": "pending Step 3 eval_gen.py",
            "classifier_agreement_pct": "pending Step 2 Best Classifier",
            "notes": "From-scratch SN Discriminator, LS=0.1, TTUR, λ=5.0",
        },
    ]
    write_table_2_3(
        rows,
        Path("results/tables/table_2_3_vaegan_comparison.csv"),
        Path("results/tables/table_2_3_vaegan_comparison.md"),
    )
    print("Saved Fig. 4, Fig. 5, Fig. 7, and Table 2.3 (CSV + MD).")


if __name__ == "__main__":
    main()
