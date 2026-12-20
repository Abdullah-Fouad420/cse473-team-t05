"""Generate all 14 publication-grade AE vs. VAE comparative & standalone VAE figures.

Outputs (300 DPI PNGs in results/figures/):
  Standalone VAE:
    - vae_fig2_training_curves.png
    - vae_fig3_val_reconstructions.png
    - vae_fig4_latent_analysis.png
    - vae_fig5_confusion_matrix.png
  AE vs. VAE Comparative:
    - cmp_fig01_architecture_math.png
    - cmp_fig02_training_and_rate_distortion.png
    - cmp_fig03_reconstructions_and_error_maps.png
    - cmp_fig04_latent_geometry_and_gaussianity.png
    - cmp_fig05_latent_maps_umap_tsne.png
    - cmp_fig06_class_overlap_heatmaps.png
    - cmp_fig07_traversals_disentanglement.png
    - cmp_fig08_interpolations_and_holes.png
    - cmp_fig09_prior_generation.png
    - cmp_fig10_classifiers_and_confusion.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from scipy import stats as scipy_stats

from src.analysis.confusion_matrix import DEFAULT_T05_CLASSES as CLASS_NAMES
from src.analysis.latent_space import load_val_split, load_winner_autoencoder
from src.analysis.vae_latent_space import _slerp, load_winner_vae
from src.models.vae import ConvVAE

AE_BLUE = "#2563EB"
VAE_RED = "#DC2626"
VAE_TEAL = "#0D9488"
VAE_AMBER = "#D97706"
SUP_SLATE = "#64748B"
RES_PURPLE = "#7C3AED"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Standalone VAE Figures (vae_fig2, vae_fig3, vae_fig4, vae_fig5)
# ---------------------------------------------------------------------------
def plot_vae_fig2(vae_runs: Dict[str, dict], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = {
        "vae_run1_default": "#0284C7",
        "vae_run2_latent32": "#7C3AED",
        "vae_run3_latent128": VAE_TEAL,
        "vae_run4_beta025": VAE_AMBER,
        "vae_run5_beta4": VAE_RED,
    }
    labels = {
        "vae_run1_default": "d=64, β=1.0",
        "vae_run2_latent32": "d=32, β=1.0",
        "vae_run3_latent128": "d=128, β=1.0",
        "vae_run4_beta025": "d=128, β=0.25",
        "vae_run5_beta4": "d=128, β=4.0 (Winner)",
    }
    for rid, r in vae_runs.items():
        ep = [h["epoch"] for h in r["history"]]
        axes[0].plot(ep, [h["val_mse"] for h in r["history"]], label=labels[rid], color=colors[rid], lw=2)
        axes[1].plot(ep, [h["val_kl"] for h in r["history"]], label=labels[rid], color=colors[rid], lw=2)
        axes[2].plot(ep, [h["val_elbo_loss"] for h in r["history"]], label=labels[rid], color=colors[rid], lw=2)

    axes[0].set(title="VAL Reconstruction MSE (Deterministic μ)", xlabel="Epoch", ylabel="Per-pixel MSE")
    axes[1].set(title="VAL KL Divergence D_KL(q(z|x) || N(0,I))", xlabel="Epoch", ylabel="KL (nats / image)")
    axes[2].set(title="VAL β-ELBO Objective", xlabel="Epoch", ylabel="SSE + β·KL")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=True, fontsize=8)
    fig.suptitle("Step 2 (VAE Track): 5-Run Controlled Training Curves (30 Epochs, RTX 3050)", y=1.03)
    fig.tight_layout()
    _save(fig, out_dir / "vae_fig2_training_curves.png")


@torch.no_grad()
def plot_vae_fig3(val_images: np.ndarray, val_labels: np.ndarray, vae_win: ConvVAE, vae_b1: ConvVAE, device: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(4, 10, figsize=(15, 6.4))
    gen = torch.Generator(device=device).manual_seed(42)
    row_titles = ["Original (64×64)", "VAE β=1.0 (μ)", "Winner VAE β=4.0 (μ)", "Winner VAE (z ~ q)"]
    for c in range(10):
        idx = int(np.where(val_labels == c)[0][0])
        x = torch.from_numpy(np.ascontiguousarray(val_images[idx : idx + 1].transpose(0, 3, 1, 2))).to(device).float().div_(255.0)
        r_b1 = vae_b1.decode(vae_b1.encode(x, sample=False))[0].cpu().numpy().transpose(1, 2, 0)
        mu, lv = vae_win.encode_params(x)
        r_w_det = vae_win.decode(mu)[0].cpu().numpy().transpose(1, 2, 0)
        r_w_sto = vae_win.decode(vae_win.reparameterize(mu, lv, generator=gen))[0].cpu().numpy().transpose(1, 2, 0)
        imgs = [val_images[idx] / 255.0, r_b1, r_w_det, r_w_sto]
        for r_i, im in enumerate(imgs):
            axes[r_i, c].imshow(np.clip(im, 0, 1))
            axes[r_i, c].set_xticks([])
            axes[r_i, c].set_yticks([])
            if r_i == 0:
                axes[r_i, c].set_title(CLASS_NAMES[c], fontsize=8.5, pad=4)
            if c == 0:
                axes[r_i, c].set_ylabel(row_titles[r_i], fontsize=8.5, fontweight="bold", labelpad=6)
    fig.suptitle("Step 2 (VAE Track): VAL Reconstructions Across All 10 Classes", y=1.01)
    fig.tight_layout()
    _save(fig, out_dir / "vae_fig3_val_reconstructions.png")


def plot_vae_fig4(arrs: dict, vae_s3: dict, val_images: np.ndarray, vae_win: ConvVAE, device: str, out_dir: Path) -> None:
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22)
    cmap = plt.get_cmap("tab10")
    y = arrs["val_labels"]

    # Panel A: UMAP
    ax_a = fig.add_subplot(gs[0, 0])
    um = arrs["umap_vae"]
    for c in range(10):
        m = y == c
        ax_a.scatter(um[m, 0], um[m, 1], s=10, alpha=0.72, color=cmap(c), label=CLASS_NAMES[c])
    ax_a.set_title(
        f"(a) VAE UMAP (128-D 10-NN={vae_s3['overlap_vae']['overall_10nn_purity']*100:.1f}%, "
        f"Sil={vae_s3['overlap_vae']['silhouette_score']:+.3f})"
    )
    ax_a.set_xlabel("UMAP-1")
    ax_a.set_ylabel("UMAP-2")
    ax_a.legend(ncol=2, fontsize=7.5, markerscale=1.4, frameon=True, loc="best")

    # Panel B: 10-NN class overlap heatmap
    ax_b = fig.add_subplot(gs[0, 1])
    cm10 = arrs["knn10_cm_vae"] * 100.0
    im_b = ax_b.imshow(cm10, cmap="Blues", vmin=0, vmax=max(45.0, cm10.max()))
    ax_b.set_xticks(range(10))
    ax_b.set_yticks(range(10))
    ax_b.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=7.5)
    ax_b.set_yticklabels(CLASS_NAMES, fontsize=7.5)
    ax_b.set_title("(b) 128-D 10-NN Class Neighborhood Matrix (%)")
    for i in range(10):
        for j in range(10):
            v = cm10[i, j]
            if v >= 8.0 or i == j:
                ax_b.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                          color="white" if v > 25 else "black")
    fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.04)

    # Panel C: Top-4 KL Traversals
    ax_c = fig.add_subplot(gs[1, 0])
    z_vae = arrs["z_vae"]
    top_dims = vae_s3["traversals_vae"]["top_dims"][:4]
    alphas = np.linspace(-3.0, 3.0, 7)
    z0 = torch.from_numpy(z_vae[42:43]).float().to(device)
    grid_rows = []
    with torch.no_grad():
        for d_idx in top_dims:
            row_imgs = []
            for a in alphas:
                zm = z0.clone()
                zm[0, d_idx] = float(a)
                row_imgs.append(np.clip(vae_win.decode(zm)[0].cpu().numpy().transpose(1, 2, 0), 0, 1))
            grid_rows.append(np.concatenate(row_imgs, axis=1))
    ax_c.imshow(np.concatenate(grid_rows, axis=0))
    ax_c.set_xticks(np.linspace(32, 7 * 64 - 32, 7))
    ax_c.set_xticklabels([f"{a:+.0f}" for a in alphas])
    ax_c.set_yticks(np.linspace(32, 4 * 64 - 32, 4))
    ax_c.set_yticklabels([f"z[{d}]" for d in top_dims])
    ax_c.set_title("(c) Top-4 KL Latent Traversals (Anchor #42: box turtle)")
    ax_c.set_xlabel("Latent Coordinate Value (Prior N(0,1) units)")

    # Panel D: Prior samples N(0, I)
    ax_d = fig.add_subplot(gs[1, 1])
    gen = torch.Generator(device=device).manual_seed(42)
    with torch.no_grad():
        _, p_imgs = vae_win.sample_prior(16, device=device, generator=gen)
    p_np = np.clip(p_imgs.cpu().numpy().transpose(0, 2, 3, 1), 0, 1)
    big = np.concatenate([np.concatenate(p_np[r * 4 : (r + 1) * 4], axis=1) for r in range(4)], axis=0)
    ax_d.imshow(big)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.set_title("(d) Unconditional Prior Samples z ~ N(0, I_128)")

    fig.suptitle(f"Step 3 (VAE Track): Latent Space Analysis ({vae_s3['winner_vae']['winner_run_id']})", y=0.98)
    _save(fig, out_dir / "vae_fig4_latent_analysis.png")


def plot_vae_fig5(vae_cm_json: dict, out_dir: Path) -> None:
    cm = np.array(vae_cm_json["confusion_matrix"], dtype=int)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.3, 1.0]})
    im = ax1.imshow(cm, cmap="Reds")
    ax1.set_xticks(range(10))
    ax1.set_yticks(range(10))
    ax1.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8)
    ax1.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    ax1.set_title(
        f"VAE Best Classifier TEST Confusion Matrix\n"
        f"({vae_cm_json['selected_run_id']} | Acc={vae_cm_json['test_top1_acc']:.2f}%, F1={vae_cm_json['test_macro_f1']:.2f}%)"
    )
    for i in range(10):
        for j in range(10):
            ax1.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                     color="white" if cm[i, j] > cm.max() * 0.55 else "black")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    f1s = [vae_cm_json["per_class_f1"][c] for c in CLASS_NAMES]
    y_pos = np.arange(10)
    ax2.barh(y_pos, f1s, color=VAE_RED, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(CLASS_NAMES)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("TEST F1 Score (%)")
    ax2.set_title("Per-Class TEST F1 (Fine-Tuned VAE)")
    for i, v in enumerate(f1s):
        ax2.text(v + 1.2, i, f"{v:.1f}%", va="center", fontsize=8)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save(fig, out_dir / "vae_fig5_confusion_matrix.png")


# ---------------------------------------------------------------------------
# 2. 10 Crucial AE vs. VAE Comparative Figures (cmp_fig01 .. cmp_fig10)
# ---------------------------------------------------------------------------
def plot_cmp_01(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5.4))
    ax.axis("off")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.4)

    def _box(x, y, w, h, text, fc, ec="#1E293B", lw=1.4, fs=9):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#0F172A")

    # Row 1: Deterministic AE
    ax.text(0.2, 4.45, "Deterministic ConvAE (Team T05 Winner: run3_latent128)", fontsize=11, fontweight="bold", color=AE_BLUE)
    _box(0.2, 3.2, 1.8, 0.9, "Input x\n64×64×3\n(12,288)", "#EFF6FF", AE_BLUE)
    _box(2.5, 3.2, 2.3, 0.9, "ConvEncoder\n3×Conv(k4,s2)\n8,192 → 128", "#DBEAFE", AE_BLUE)
    _box(5.3, 3.2, 1.8, 0.9, "Point Code z\n∈ ℝ¹²⁸\n(Unbounded)", "#BFDBFE", AE_BLUE)
    _box(7.6, 3.2, 2.3, 0.9, "ConvDecoder\n128 → 8,192\n3×TConv(k4,s2)", "#DBEAFE", AE_BLUE)
    _box(10.4, 3.2, 3.3, 0.9, "Loss: ||x − x̂||² / N\n2,436,867 params\nRotational Invariance", "#EFF6FF", AE_BLUE, fs=8.5)
    for x0, x1 in [(2.05, 2.45), (4.85, 5.25), (7.15, 7.55), (9.95, 10.35)]:
        ax.annotate("", xy=(x1, 3.65), xytext=(x0, 3.65), arrowprops=dict(arrowstyle="->", lw=1.8, color=AE_BLUE))

    # Row 2: Variational Autoencoder
    ax.text(0.2, 2.25, "Convolutional β-VAE (Winner: vae_run5_beta4, d=128, β=4.0)", fontsize=11, fontweight="bold", color=VAE_RED)
    _box(0.2, 0.8, 1.8, 1.0, "Input x\n64×64×3\n(12,288)", "#FEF2F2", VAE_RED)
    _box(2.5, 0.8, 2.3, 1.0, "ConvVAEEncoder\nShared Backbone\n→ (μ, log σ²)", "#FEE2E2", VAE_RED)
    _box(5.3, 0.8, 2.1, 1.0, "Reparameterize\nz = μ + σ ⊙ ε\nε ~ N(0, I₁₂₈)", "#FECACA", VAE_RED, fs=8.5)
    _box(7.9, 0.8, 2.1, 1.0, "ConvDecoder\n128 → 8,192\n3×TConv(k4,s2)", "#FEE2E2", VAE_RED)
    _box(10.5, 0.8, 3.2, 1.0, "ELBO: SSE + β·KL(q||p)\n3,485,571 params\nClassifier Parity: 1,215,818", "#FEF2F2", VAE_RED, fs=8.3)
    for x0, x1 in [(2.05, 2.45), (4.85, 5.25), (7.45, 7.85), (10.05, 10.45)]:
        ax.annotate("", xy=(x1, 1.3), xytext=(x0, 1.3), arrowprops=dict(arrowstyle="->", lw=1.8, color=VAE_RED))

    fig.suptitle("Architectural & Mathematical Comparison: ConvAE vs. ConvVAE (64×64 RGB)", y=0.98)
    _save(fig, out_dir / "cmp_fig01_architecture_math.png")


def plot_cmp_02(ae_runs: Dict[str, dict], vae_runs: Dict[str, dict], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # (a) VAL MSE curves (d=128)
    ax = axes[0, 0]
    ep_ae = [h["epoch"] for h in ae_runs["run3_latent128"]["history"]]
    ax.plot(ep_ae, [h["val_mse"] for h in ae_runs["run3_latent128"]["history"]], color=AE_BLUE, lw=2.2, label="AE (d=128, β=0)")
    for rid, col, lbl in [
        ("vae_run4_beta025", VAE_AMBER, "VAE (d=128, β=0.25)"),
        ("vae_run3_latent128", VAE_TEAL, "VAE (d=128, β=1.0)"),
        ("vae_run5_beta4", VAE_RED, "VAE (d=128, β=4.0, Winner)"),
    ]:
        ep = [h["epoch"] for h in vae_runs[rid]["history"]]
        ax.plot(ep, [h["val_mse"] for h in vae_runs[rid]["history"]], color=col, lw=2.0, label=lbl)
    ax.set(title="(a) VAL Reconstruction MSE (d=128)", xlabel="Epoch", ylabel="Per-pixel MSE")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(alpha=0.25)

    # (b) VAL KL curves
    ax = axes[0, 1]
    for rid, col, lbl in [
        ("vae_run4_beta025", VAE_AMBER, "β=0.25 (169.3 nats)"),
        ("vae_run3_latent128", VAE_TEAL, "β=1.0 (70.2 nats)"),
        ("vae_run5_beta4", VAE_RED, "β=4.0 (23.4 nats)"),
    ]:
        ep = [h["epoch"] for h in vae_runs[rid]["history"]]
        ax.plot(ep, [h["val_kl"] for h in vae_runs[rid]["history"]], color=col, lw=2.0, label=lbl)
    ax.set(title="(b) VAL KL Divergence vs. β (5-Epoch Warmup)", xlabel="Epoch", ylabel="KL (nats / image)")
    ax.legend(frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)

    # (c) Rate-Distortion-Semantics frontier
    ax = axes[1, 0]
    pts = [
        ("AE (β=0)", 19.31, 46.88, AE_BLUE, "o"),
        ("VAE β=0.25", vae_runs["vae_run4_beta025"]["final_val_psnr_db"], vae_runs["vae_run4_beta025"]["probe_val_macro_f1_pct"], VAE_AMBER, "s"),
        ("VAE β=1.0", vae_runs["vae_run3_latent128"]["final_val_psnr_db"], vae_runs["vae_run3_latent128"]["probe_val_macro_f1_pct"], VAE_TEAL, "^"),
        ("VAE β=4.0", vae_runs["vae_run5_beta4"]["final_val_psnr_db"], vae_runs["vae_run5_beta4"]["probe_val_macro_f1_pct"], VAE_RED, "D"),
    ]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    ax.plot(xs, ys, "--", color="#94A3B8", lw=1.4, zorder=1)
    for lbl, x, y, col, mk in pts:
        ax.scatter([x], [y], color=col, marker=mk, s=95, zorder=3, edgecolors="black", linewidths=0.8)
        ax.annotate(f"{lbl}\n({x:.2f} dB, {y:.2f}%)", (x, y), xytext=(6, 6), textcoords="offset points", fontsize=8, fontweight="bold", color=col)
    ax.set(title="(c) Rate–Distortion–Semantics Frontier (d=128)", xlabel="VAL PSNR (dB)  [Reconstruction Fidelity →]", ylabel="VAL Linear-Probe Macro-F1 (%)  [Semantics →]")
    ax.set_xlim(16.1, 20.1)
    ax.set_ylim(45.5, 53.2)
    ax.grid(alpha=0.25)

    # (d) Latent dim scaling d=32, 64, 128
    ax = axes[1, 1]
    dims = ["d=32", "d=64", "d=128"]
    ae_f1 = [44.56, 45.35, 46.88]
    vae_f1 = [
        vae_runs["vae_run2_latent32"]["probe_val_macro_f1_pct"],
        vae_runs["vae_run1_default"]["probe_val_macro_f1_pct"],
        vae_runs["vae_run3_latent128"]["probe_val_macro_f1_pct"],
    ]
    x_pos = np.arange(3)
    w = 0.34
    b1 = ax.bar(x_pos - w / 2, ae_f1, width=w, color=AE_BLUE, label="AE (β=0)")
    b2 = ax.bar(x_pos + w / 2, vae_f1, width=w, color=VAE_TEAL, label="VAE (β=1.0)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dims)
    ax.set_ylim(40, 54)
    ax.set(title="(d) Latent Dimension Scaling (β=1.0 vs. AE)", ylabel="VAL Linear-Probe Macro-F1 (%)")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Step 2 Comparison: Training Dynamics & Information Bottleneck Trade-off", y=0.98)
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig02_training_and_rate_distortion.png")


@torch.no_grad()
def plot_cmp_03(val_images: np.ndarray, val_labels: np.ndarray, ae_model, vae_win: ConvVAE, device: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(6, 10, figsize=(15, 9.0))
    gen = torch.Generator(device=device).manual_seed(42)
    row_titles = ["Original", "AE (d=128)", "AE 3× Error", "VAE β=4 (μ)", "VAE 3× Error", "VAE (z ~ q)"]
    for c in range(10):
        idx = int(np.where(val_labels == c)[0][0])
        orig = val_images[idx] / 255.0
        x = torch.from_numpy(np.ascontiguousarray(val_images[idx : idx + 1].transpose(0, 3, 1, 2))).to(device).float().div_(255.0)
        ae_r = np.clip(ae_model(x)["recon"][0].cpu().numpy().transpose(1, 2, 0), 0, 1)
        mu, lv = vae_win.encode_params(x)
        vae_r = np.clip(vae_win.decode(mu)[0].cpu().numpy().transpose(1, 2, 0), 0, 1)
        vae_s = np.clip(vae_win.decode(vae_win.reparameterize(mu, lv, generator=gen))[0].cpu().numpy().transpose(1, 2, 0), 0, 1)

        ae_err = np.clip(np.abs(orig - ae_r).mean(axis=2) * 3.0, 0, 1)
        vae_err = np.clip(np.abs(orig - vae_r).mean(axis=2) * 3.0, 0, 1)

        rows = [(orig, None), (ae_r, None), (ae_err, "magma"), (vae_r, None), (vae_err, "magma"), (vae_s, None)]
        for r_i, (im, cm) in enumerate(rows):
            axes[r_i, c].imshow(im, cmap=cm, vmin=0 if cm else None, vmax=1 if cm else None)
            axes[r_i, c].set_xticks([])
            axes[r_i, c].set_yticks([])
            if r_i == 0:
                axes[r_i, c].set_title(CLASS_NAMES[c], fontsize=8.5, pad=4)
            if c == 0:
                axes[r_i, c].set_ylabel(row_titles[r_i], fontsize=8.5, fontweight="bold", labelpad=6)

    fig.suptitle("Reconstruction Quality & 3× Error Heatmaps: AE (19.31 dB) vs. Winner VAE β=4.0 (16.60 dB)", y=0.99)
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig03_reconstructions_and_error_maps.png")


def plot_cmp_04(arrs: dict, vae_s3: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    z_ae = arrs["z_ae"]
    z_vae = arrs["z_vae"]

    # (a) L2 norm shells
    ax = axes[0, 0]
    n_ae = np.linalg.norm(z_ae, axis=1)
    n_vae = np.linalg.norm(z_vae, axis=1)
    ax.hist(n_ae, bins=35, density=True, alpha=0.65, color=AE_BLUE, label=f"AE: {n_ae.mean():.1f} ± {n_ae.std():.1f}")
    ax.hist(n_vae, bins=35, density=True, alpha=0.65, color=VAE_RED, label=f"VAE β=4: {n_vae.mean():.1f} ± {n_vae.std():.1f}")
    ax.axvline(np.sqrt(128), color="black", ls="--", lw=1.6, label="√d = 11.31 (N(0,I₁₂₈) shell)")
    ax.set(title="(a) Latent L2 Norm Distribution ||z||₂", xlabel="||z||₂", ylabel="Density")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(alpha=0.25)

    # (b) Per-dim KL pruning spectrum across beta
    ax = axes[0, 1]
    for arr_k, col, lbl in [
        ("kl_beta025", VAE_AMBER, "β=0.25 (128/128 active)"),
        ("kl_beta1", VAE_TEAL, "β=1.0 (128/128 active)"),
        ("kl_beta4", VAE_RED, "β=4.0 (116/128 active)"),
    ]:
        s = np.sort(arrs[arr_k])[::-1]
        ax.plot(np.arange(1, len(s) + 1), s, color=col, lw=2.0, label=lbl)
    ax.set_yscale("log")
    ax.set(title="(b) Sorted Per-Dimension KL Spectrum (Information Pruning)", xlabel="Latent Dimension Rank (sorted)", ylabel="KL_j (nats, log scale)")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(alpha=0.25)

    # (c) Standardized marginal density vs N(0,1)
    ax = axes[1, 0]
    ae_std = ((z_ae - z_ae.mean(0)) / (z_ae.std(0) + 1e-8)).ravel()
    vae_std = ((z_vae - z_vae.mean(0)) / (z_vae.std(0) + 1e-8)).ravel()
    xs = np.linspace(-4, 4, 300)
    ax.hist(ae_std, bins=60, range=(-4, 4), density=True, alpha=0.45, color=AE_BLUE, label=f"AE (KS={vae_s3['geometry_comparison']['ae']['ks_stat_vs_normal']:.4f})")
    ax.hist(vae_std, bins=60, range=(-4, 4), density=True, alpha=0.45, color=VAE_RED, label=f"VAE (KS={vae_s3['geometry_comparison']['vae']['ks_stat_vs_normal']:.4f})")
    ax.plot(xs, scipy_stats.norm.pdf(xs), "k--", lw=1.8, label="Standard Normal N(0,1)")
    ax.set(title="(c) Standardized Marginal Density vs. N(0,1)", xlabel="Standardized Coordinate Value", ylabel="Density")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(alpha=0.25)

    # (d) Off-diagonal correlation Frobenius norm
    ax = axes[1, 1]
    ae_cf = vae_s3["geometry_comparison"]["ae"]["corr_frobenius_off_diag"]
    vae_cf = vae_s3["geometry_comparison"]["vae"]["corr_frobenius_off_diag"]
    ae_mc = vae_s3["geometry_comparison"]["ae"]["mean_abs_off_diag_corr"]
    vae_mc = vae_s3["geometry_comparison"]["vae"]["mean_abs_off_diag_corr"]
    bars = ax.bar(["AE (run3_latent128)", "VAE (vae_run5_beta4)"], [ae_cf, vae_cf], color=[AE_BLUE, VAE_RED], width=0.48)
    for bar, mc in zip(bars, [ae_mc, vae_mc]):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"||Corr−I||_F = {h:.2f}\nmean |r_ij| = {mc:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(ae_cf, vae_cf) * 1.25)
    ax.set(title="(d) Latent Coordinate Decorrelation ||Corr(Z) − I||_F", ylabel="Frobenius Norm (Lower = More Orthogonal)")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Latent Geometry, Gaussianity & Information Pruning: AE vs. VAE", y=0.98)
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig04_latent_geometry_and_gaussianity.png")


def plot_cmp_05(arrs: dict, ae_s3: dict, vae_s3: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    cmap = plt.get_cmap("tab10")
    y = arrs["val_labels"]

    panels = [
        (axes[0, 0], arrs["umap_ae"], f"AE UMAP (128-D 10-NN={ae_s3.get('overlap', {}).get('overall_knn_purity', 0.223)*100:.1f}%, Sil={ae_s3.get('overlap', {}).get('silhouette_overall', -0.0426):+.3f})"),
        (axes[0, 1], arrs["umap_vae"], f"VAE UMAP (128-D 10-NN={vae_s3['overlap_vae']['overall_10nn_purity']*100:.1f}%, Sil={vae_s3['overlap_vae']['silhouette_score']:+.3f})"),
        (axes[1, 0], arrs["tsne_ae"], "AE t-SNE (1,280 VAL Images)"),
        (axes[1, 1], arrs["tsne_vae"], "VAE t-SNE (1,280 VAL Images)"),
    ]
    for idx, (ax, emb, title) in enumerate(panels):
        for c in range(10):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.72, color=cmap(c), label=CLASS_NAMES[c])
        ax.set_title(title)
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        if idx == 0:
            ax.legend(ncol=2, fontsize=7.5, markerscale=1.4, frameon=True, loc="best")

    fig.suptitle("2D Latent Projections (UMAP & t-SNE) Colored by Class: AE vs. VAE", y=0.98)
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig05_latent_maps_umap_tsne.png")


def plot_cmp_06(arrs: dict, ae_s3: dict, vae_s3: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    cm_ae = arrs["knn10_cm_ae"] * 100.0
    cm_vae = arrs["knn10_cm_vae"] * 100.0
    delta = cm_vae - cm_ae

    for ax, mat, title, cmap_name, vmin, vmax in [
        (axes[0], cm_ae, "AE 10-NN Matrix (%)", "Blues", 0, 45),
        (axes[1], cm_vae, "VAE 10-NN Matrix (%)", "Reds", 0, 45),
        (axes[2], delta, "Delta (VAE − AE, % pts)", "RdBu_r", -15, 15),
    ]:
        im = ax.imshow(mat, cmap=cmap_name, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CLASS_NAMES, rotation=40, ha="right", fontsize=7.5)
        ax.set_yticklabels(CLASS_NAMES, fontsize=7.5)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("128-D Class Neighborhood Overlap: AE vs. VAE", y=1.02)
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig06_class_overlap_heatmaps.png")


@torch.no_grad()
def plot_cmp_07(arrs: dict, ae_s3: dict, vae_s3: dict, ae_model, vae_win: ConvVAE, device: str, out_dir: Path) -> None:
    fig = plt.figure(figsize=(15, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)

    # Left: AE top-4 vs VAE top-4 traversals on anchor #42
    ax_l = fig.add_subplot(gs[0, 0])
    z_ae = arrs["z_ae"]
    z_vae = arrs["z_vae"]
    ae_dims = np.argsort(-z_ae.var(axis=0))[:4].tolist()
    vae_dims = vae_s3["traversals_vae"]["top_dims"][:4]
    alphas = np.linspace(-3.0, 3.0, 7)

    rows = []
    z0_ae = torch.from_numpy(z_ae[42:43]).float().to(device)
    ae_stds = z_ae.std(axis=0)
    for d_idx in ae_dims:
        r_imgs = []
        for a in alphas:
            zm = z0_ae.clone()
            zm[0, d_idx] = z0_ae[0, d_idx] + float(a * ae_stds[d_idx])
            r_imgs.append(np.clip(ae_model.decode(zm)[0].cpu().numpy().transpose(1, 2, 0), 0, 1))
        rows.append(np.concatenate(r_imgs, axis=1))

    z0_vae = torch.from_numpy(z_vae[42:43]).float().to(device)
    for d_idx in vae_dims:
        r_imgs = []
        for a in alphas:
            zm = z0_vae.clone()
            zm[0, d_idx] = float(a)
            r_imgs.append(np.clip(vae_win.decode(zm)[0].cpu().numpy().transpose(1, 2, 0), 0, 1))
        rows.append(np.concatenate(r_imgs, axis=1))

    ax_l.imshow(np.concatenate(rows, axis=0))
    ax_l.axhline(4 * 64 - 0.5, color="white", lw=2.5)
    ax_l.set_xticks(np.linspace(32, 7 * 64 - 32, 7))
    ax_l.set_xticklabels([f"{a:+.0f}" for a in alphas])
    ax_l.set_yticks(np.linspace(32, 8 * 64 - 32, 8))
    ax_l.set_yticklabels([f"AE z[{d}]" for d in ae_dims] + [f"VAE z[{d}]" for d in vae_dims], fontsize=8.5)
    ax_l.set_title("(a) Top-4 Latent Traversals on Anchor #42 (box turtle)")
    ax_l.set_xlabel("Sweep Step (AE: α·σ_k offset  |  VAE: prior N(0,1) units)")

    # Right: 64-image population pixel change sensitivity
    ax_r = fig.add_subplot(gs[0, 1])
    vae_sens = vae_s3["traversals_vae"]["population_sensitivity_64"][:6]
    dims_lbl = [f"z[{s['dim']}]\n(KL={s['kl']:.2f})" for s in vae_sens]
    vals = [s["mean_abs_pixel_change"] for s in vae_sens]
    lums = [abs(s["delta_luminance"]) for s in vae_sens]
    y_pos = np.arange(len(vae_sens))
    ax_r.barh(y_pos - 0.18, vals, height=0.34, color=VAE_RED, label="Mean |ΔPixel|")
    ax_r.barh(y_pos + 0.18, lums, height=0.34, color=VAE_AMBER, label="|ΔLuminance|")
    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(dims_lbl, fontsize=8)
    ax_r.invert_yaxis()
    ax_r.set_xlabel("64-Image Population Effect (−2.5 → +2.5)")
    ax_r.set_title("(b) VAE Top-6 KL Dimension Sensitivity (64 VAL Images)")
    ax_r.legend(frameon=True)
    ax_r.grid(axis="x", alpha=0.25)

    fig.suptitle("Latent Traversals & Axis Sensitivity: AE vs. VAE", y=0.98)
    _save(fig, out_dir / "cmp_fig07_traversals_disentanglement.png")


@torch.no_grad()
def plot_cmp_08(arrs: dict, vae_s3: dict, ae_model, vae_win: ConvVAE, device: str, out_dir: Path) -> None:
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.24)
    z_ae = arrs["z_ae"]
    z_vae = arrs["z_vae"]
    pairs = vae_s3["interpolations_paired"]
    ts = np.linspace(0.0, 1.0, 9)

    # Top row: Visual LERP strips for pair 0 (closest) and pair 3 (farthest)
    ax_top = fig.add_subplot(gs[0, :])
    strips = []
    y_labels = []
    for p_idx in [0, 3]:
        p = pairs[p_idx]
        ia, ib = p["idx_a"], p["idx_b"]
        for tag, model, z_mat in [("AE", ae_model, z_ae), ("VAE", vae_win, z_vae)]:
            za, zb = z_mat[ia], z_mat[ib]
            zs = torch.from_numpy(np.stack([(1.0 - t) * za + t * zb for t in ts])).float().to(device)
            imgs = np.clip(model.decode(zs).cpu().numpy().transpose(0, 2, 3, 1), 0, 1)
            strips.append(np.concatenate(imgs, axis=1))
            y_labels.append(f"{tag}: {p['class_a']}→{p['class_b']}")
    ax_top.imshow(np.concatenate(strips, axis=0))
    ax_top.axhline(2 * 64 - 0.5, color="white", lw=2.5)
    ax_top.set_xticks(np.linspace(32, 9 * 64 - 32, 9))
    ax_top.set_xticklabels([f"t={t:.2f}" for t in ts])
    ax_top.set_yticks(np.linspace(32, 4 * 64 - 32, 4))
    ax_top.set_yticklabels(y_labels, fontsize=8.5, fontweight="bold")
    ax_top.set_title("(a) Linear Interpolation Strips (1−t)A + tB on Identical VAL Pairs: AE vs. VAE")

    # Bottom Left: Midpoint norm ratio across all 4 pairs
    ax_bl = fig.add_subplot(gs[1, 0])
    pair_names = [f"{p['class_a'][:6]}→{p['class_b'][:6]}" for p in pairs]
    ae_norms = [p["ae"]["midpoint_norm_ratio"] for p in pairs]
    vae_norms = [p["vae"]["midpoint_norm_ratio"] for p in pairs]
    xp = np.arange(len(pairs))
    w = 0.34
    ax_bl.bar(xp - w / 2, ae_norms, width=w, color=AE_BLUE, label="AE Midpoint Norm Ratio")
    ax_bl.bar(xp + w / 2, vae_norms, width=w, color=VAE_RED, label="VAE Midpoint Norm Ratio")
    ax_bl.axhline(1.0, color="black", ls="--", lw=1.0)
    ax_bl.set_xticks(xp)
    ax_bl.set_xticklabels(pair_names)
    ax_bl.set_ylim(0.5, 1.12)
    ax_bl.set(title="(b) Midpoint Norm Collapse ||z(0.5)|| / Mean Endpoint Norm", ylabel="Relative Norm Ratio")
    ax_bl.legend(frameon=True, fontsize=8)
    ax_bl.grid(axis="y", alpha=0.25)

    # Bottom Right: LERP vs SLERP Sobel edge sharpness ratio
    ax_br = fig.add_subplot(gs[1, 1])
    ae_lerp_e = [p["ae"]["midpoint_edge_ratio_lerp"] for p in pairs]
    vae_lerp_e = [p["vae"]["midpoint_edge_ratio_lerp"] for p in pairs]
    ae_slerp_e = [p["ae"]["midpoint_edge_ratio_slerp"] for p in pairs]
    w2 = 0.26
    ax_br.bar(xp - w2, ae_lerp_e, width=w2, color=AE_BLUE, label="AE LERP")
    ax_br.bar(xp, ae_slerp_e, width=w2, color="#60A5FA", label="AE SLERP")
    ax_br.bar(xp + w2, vae_lerp_e, width=w2, color=VAE_RED, label="VAE LERP")
    ax_br.axhline(1.0, color="black", ls="--", lw=1.0)
    ax_br.set_xticks(xp)
    ax_br.set_xticklabels(pair_names)
    ax_br.set_ylim(0.5, 1.15)
    ax_br.set(title="(c) Midpoint Sobel Edge Sharpness Ratio (vs. Endpoints)", ylabel="Edge Sharpness Ratio")
    ax_br.legend(frameon=True, fontsize=8)
    ax_br.grid(axis="y", alpha=0.25)

    fig.suptitle("Latent Interpolations & Empty Interior Holes (Slide 23 & Slide 28)", y=0.98)
    _save(fig, out_dir / "cmp_fig08_interpolations_and_holes.png")


@torch.no_grad()
def plot_cmp_09(val_images: np.ndarray, arrs: dict, vae_s3: dict, ae_model, vae_win: ConvVAE, vae_b1: ConvVAE, device: str, out_dir: Path) -> None:
    fig, axes = plt.subplots(4, 8, figsize=(14, 7.2))
    rng = np.random.default_rng(42)
    z_std = torch.from_numpy(rng.standard_normal((8, 128)).astype(np.float32)).to(device)
    z_ae = arrs["z_ae"]
    mu_ae = z_ae.mean(axis=0)
    cov_ae = np.cov(z_ae, rowvar=False) + 1e-4 * np.eye(128)
    z_ae_emp = torch.from_numpy(rng.multivariate_normal(mu_ae, cov_ae, size=8).astype(np.float32)).to(device)

    rows = [
        ("Real VAL", val_images[:8] / 255.0),
        ("AE N(0, I)", np.clip(ae_model.decode(z_std).cpu().numpy().transpose(0, 2, 3, 1), 0, 1)),
        ("AE Emp. Gauss", np.clip(ae_model.decode(z_ae_emp).cpu().numpy().transpose(0, 2, 3, 1), 0, 1)),
        ("VAE β=4 N(0, I)", np.clip(vae_win.decode(z_std).cpu().numpy().transpose(0, 2, 3, 1), 0, 1)),
    ]
    for r_i, (r_lbl, imgs) in enumerate(rows):
        for c_i in range(8):
            axes[r_i, c_i].imshow(imgs[c_i])
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
            if c_i == 0:
                axes[r_i, c_i].set_ylabel(r_lbl, fontsize=9, fontweight="bold", labelpad=8)

    ps = vae_s3["prior_sampling"]
    fig.suptitle(
        f"Prior Generation z ~ N(0, I₁₂₈) Showdown | Nearest VAL Dist: "
        f"AE N(0,I)={ps['ae_prior_N0I']['mean_nearest_val_latent_dist']:.1f} vs. "
        f"VAE N(0,I)={ps['vae_prior_N0I']['mean_nearest_val_latent_dist']:.1f}",
        y=0.99,
    )
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig09_prior_generation.png")


def plot_cmp_10(ae_s4_cm: dict, vae_s4: dict, vae_cm: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))

    # Load AE Table 1.3 & Table 1.4
    with open("results/tables/table_1_3.csv", "r", encoding="utf-8") as f:
        t13 = list(csv.DictReader(f))
    with open("results/tables/table_1_4.csv", "r", encoding="utf-8") as f:
        t14 = list(csv.DictReader(f))

    # (a) 100% TEST Macro-F1 bar chart
    ax = axes[0, 0]
    names = ["Frozen\nLinear (1a)", "Frozen\nMLP (1b)", "Fine-Tuned\nEncoder (2)", "Supervised\nBaseline (3)", "ResNet-18\n(Ref)"]
    ae_100 = [float(t13[0]["test_macro_f1_pct"]), float(t13[1]["test_macro_f1_pct"]), float(t13[2]["test_macro_f1_pct"]), float(t13[3]["test_macro_f1_pct"]), float(t13[4]["test_macro_f1_pct"])]
    vae_100 = [
        vae_s4["winners_100pct"]["vae_c1a"]["test_macro_f1"],
        vae_s4["winners_100pct"]["vae_c1b"]["test_macro_f1"],
        vae_s4["winners_100pct"]["vae_c2"]["test_macro_f1"],
        None,
        None,
    ]
    xp = np.arange(5)
    w = 0.34
    ax.bar(xp[:3] - w / 2, ae_100[:3], width=w, color=AE_BLUE, label="AE Track")
    ax.bar(xp[:3] + w / 2, vae_100[:3], width=w, color=VAE_RED, label="VAE Track (β=4.0)")
    ax.bar(xp[3], ae_100[3], width=w, color=SUP_SLATE, label="Supervised Baseline")
    ax.bar(xp[4], ae_100[4], width=w, color=RES_PURPLE, label="Pretrained ResNet-18")
    for i, v in enumerate(ae_100):
        x_t = xp[i] - w / 2 if i < 3 else xp[i]
        ax.text(x_t, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for i in range(3):
        ax.text(xp[i] + w / 2, vae_100[i] + 0.8, f"{vae_100[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 108)
    ax.set(title="(a) 100% Labels: TEST Macro-F1 (%) Across All Classifiers", ylabel="TEST Macro-F1 (%)")
    ax.legend(frameon=True, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # (b) 10% 3-seed label efficiency
    ax = axes[0, 1]
    def _parse_ms(s: str) -> Tuple[float, float]:
        parts = s.replace("±", "+/-").split("+/-")
        return float(parts[0].strip()), float(parts[1].strip())

    ae_10_lin_m, ae_10_lin_s = _parse_ms(t14[0]["test_macro_f1_10_pct"])
    ae_10_ft_m, ae_10_ft_s = _parse_ms(t14[1]["test_macro_f1_10_pct"])
    sup_10_m, sup_10_s = _parse_ms(t14[2]["test_macro_f1_10_pct"])
    v_lin = vae_s4["runs_10pct"]["vae_c1a"]["agg"]
    v_ft = vae_s4["runs_10pct"]["vae_c2"]["agg"]

    cats = ["Frozen Linear (1a)", "Fine-Tuned (2)", "Supervised (3)"]
    xp2 = np.arange(3)
    ax.bar(xp2[:2] - w / 2, [ae_10_lin_m, ae_10_ft_m], yerr=[ae_10_lin_s, ae_10_ft_s], capsize=4, width=w, color=AE_BLUE, label="AE Track")
    ax.bar(xp2[:2] + w / 2, [v_lin["test_f1_mean"], v_ft["test_f1_mean"]], yerr=[v_lin["test_f1_sd"], v_ft["test_f1_sd"]], capsize=4, width=w, color=VAE_RED, label="VAE Track")
    ax.bar(xp2[2], sup_10_m, yerr=sup_10_s, capsize=4, width=w, color=SUP_SLATE, label="Supervised Baseline")
    ax.set_xticks(xp2)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 75)
    ax.set(title="(b) 10% Labels (3 Seeds): TEST Macro-F1 (Mean ± SD)", ylabel="TEST Macro-F1 (%)")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # (c) Per-class TEST F1 (Fine-Tuned AE vs Fine-Tuned VAE)
    ax = axes[1, 0]
    ae_pcf1 = [ae_s4_cm["per_class_f1"][c] * 100.0 for c in CLASS_NAMES]
    vae_pcf1 = [vae_cm["per_class_f1"][c] for c in CLASS_NAMES]
    xp3 = np.arange(10)
    ax.bar(xp3 - 0.18, ae_pcf1, width=0.36, color=AE_BLUE, label="Fine-Tuned AE")
    ax.bar(xp3 + 0.18, vae_pcf1, width=0.36, color=VAE_RED, label="Fine-Tuned VAE")
    ax.set_xticks(xp3)
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set(title="(c) Per-Class TEST F1: Fine-Tuned AE vs. Fine-Tuned VAE", ylabel="TEST F1 (%)")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # (d) Confusion Matrix Delta (VAE - AE)
    ax = axes[1, 1]
    cm_ae = np.array(ae_s4_cm["confusion_matrix"], dtype=int)
    cm_vae = np.array(vae_cm["confusion_matrix"], dtype=int)
    diff = cm_vae - cm_ae
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-6, vmax=6)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(CLASS_NAMES, fontsize=8)
    ax.set_title("(d) TEST Confusion Matrix Delta (VAE − AE)")
    for i in range(10):
        for j in range(10):
            if diff[i, j] != 0:
                ax.text(j, i, f"{diff[i, j]:+d}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Step 4 Downstream Classification Comparison: AE vs. VAE", y=0.98)
    fig.tight_layout()
    _save(fig, out_dir / "cmp_fig10_classifiers_and_confusion.png")


def generate_all_figures(data_path: str | Path = "data/dataset_64x64.npz", out_dir: str | Path = "results/figures") -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir)
    val_images, val_labels = load_val_split(data_path)

    ae_runs = {rid: _load_json(f"results/runs/{rid}.json") for rid in ["run1_default", "run2_latent32", "run3_latent128", "run4_denoise"]}
    vae_runs = {rid: _load_json(f"results/vae/runs/{rid}.json") for rid in ["vae_run1_default", "vae_run2_latent32", "vae_run3_latent128", "vae_run4_beta025", "vae_run5_beta4"]}
    ae_s3 = _load_json("results/step3_latent_analysis.json")
    vae_s3 = _load_json("results/vae/step3_vae_latent_analysis.json")
    ae_s4_cm = _load_json("results/step4b_confusion_summary.json")
    vae_s4 = _load_json("results/vae/step4_vae_summary.json")
    vae_cm = _load_json("results/vae/step4_vae_confusion_summary.json")
    arrs = dict(np.load("results/vae/step3_vae_arrays.npz"))

    ae_model = load_winner_autoencoder("checkpoints/run3_latent128/last_ckpt.pt", latent_dim=128, device=device)
    vae_win, _ = load_winner_vae("results/vae/vae_selection.json", device=device)
    vae_b1 = ConvVAE(latent_dim=128, channels=(32, 64, 128)).to(device)
    vae_b1.load_state_dict(torch.load("checkpoints/vae/vae_run3_latent128/last_ckpt.pt", map_location=device, weights_only=False)["model"])
    vae_b1.eval()

    plot_vae_fig2(vae_runs, out)
    plot_vae_fig3(val_images, val_labels, vae_win, vae_b1, device, out)
    plot_vae_fig4(arrs, vae_s3, val_images, vae_win, device, out)
    plot_vae_fig5(vae_cm, out)

    plot_cmp_01(out)
    plot_cmp_02(ae_runs, vae_runs, out)
    plot_cmp_03(val_images, val_labels, ae_model, vae_win, device, out)
    plot_cmp_04(arrs, vae_s3, out)
    plot_cmp_05(arrs, ae_s3, vae_s3, out)
    plot_cmp_06(arrs, ae_s3, vae_s3, out)
    plot_cmp_07(arrs, ae_s3, vae_s3, ae_model, vae_win, device, out)
    plot_cmp_08(arrs, vae_s3, ae_model, vae_win, device, out)
    plot_cmp_09(val_images, arrs, vae_s3, ae_model, vae_win, vae_b1, device, out)
    plot_cmp_10(ae_s4_cm, vae_s4, vae_cm, out)
    print(f"Generated all 14 figures in {out}/")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/dataset_64x64.npz")
    p.add_argument("--out-dir", default="results/figures")
    args = p.parse_args()
    generate_all_figures(args.data, args.out_dir)


if __name__ == "__main__":
    main()
