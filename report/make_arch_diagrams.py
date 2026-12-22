"""Generate crisp architecture block diagrams for Milestone 2 Report Chapter 2."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

NAVY = "#0B3D5C"
GOLD = "#B8860B"
SLATE = "#334155"
TEAL = "#1B6B63"
RED_ACCENT = "#8B2635"


def _box(ax, x, y, w, h, title, subtitle="", fc="#F1F5F9", ec=NAVY, title_color="#0F172A", lw=1.2, fs=8.5):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(p)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center",
                fontsize=fs - 1.3, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, color=NAVY):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=color, lw=1.2),
    )


def make_classifiers_diagram(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), dpi=220)
    specs = [
        (
            "1. SmallResNet (Residual CNN)",
            "2,797,610 params  |  From Scratch (Kaiming Init)",
            NAVY, "#EBF3FA",
            [
                ("Input RGB (z-score)", "(B, 3, 64, 64)"),
                ("Stem: Conv 3x3 (s=1) + BN + ReLU", "(B, 32, 64, 64)  [no maxpool]"),
                ("Stage 1: 2x BasicBlock (32, s=1)", "(B, 32, 64, 64)"),
                ("Stage 2: 2x BasicBlock (64, s=2)", "(B, 64, 32, 32)  [1x1 skip proj]"),
                ("Stage 3: 2x BasicBlock (128, s=2)", "(B, 128, 16, 16)"),
                ("Stage 4: 2x BasicBlock (256, s=2)", "(B, 256, 8, 8)"),
                ("GAP -> Dropout(0.2) -> Linear(256, 10)", "Logits: (B, 10)"),
            ],
        ),
        (
            "2. SmallMobileNetV2 (Efficient CNN)",
            "900,298 params (3.1x smaller)  |  From Scratch",
            TEAL, "#EAF6F4",
            [
                ("Input RGB (z-score)", "(B, 3, 64, 64)"),
                ("Stem: Conv 3x3 (s=1) + BN + ReLU6", "(B, 32, 64, 64)"),
                ("MBConv t=1, c=16 (x1, s=1) -> t=6, c=24 (x2, s=2)", "(B, 24, 32, 32)"),
                ("MBConv t=6, c=32 (x3, s=2) -> c=64 (x3, s=2)", "(B, 64, 8, 8)"),
                ("MBConv t=6, c=96 (x2, s=1) -> c=160 (x2, s=2)", "(B, 160, 4, 4)"),
                ("Head Conv 1x1 (160->320) + BN + ReLU6", "(B, 320, 4, 4)"),
                ("GAP -> Dropout(0.2) -> Linear(320, 10)", "Logits: (B, 10)"),
            ],
        ),
        (
            "3. SmallViT (64x64 Vision Transformer)",
            "2,721,226 params  |  From Scratch (Trunc. Normal)",
            GOLD, "#FDF7E7",
            [
                ("Input RGB (z-score)", "(B, 3, 64, 64)"),
                ("8x8 Patch Projection (Conv 8x8, s=8)", "(B, 64, 192)  [64 patch tokens]"),
                ("Prepend [CLS] + Learnable PosEmbed + Drop", "(B, 65, 192)  [65 tokens total]"),
                ("6x Pre-LN Transformer: LN -> MHSA (6 heads)", "Residual: x + MHSA(LN(x))"),
                ("6x Pre-LN Transformer: LN -> GELU MLP", "192 -> 768 -> 192 + Residual"),
                ("Extract [CLS] Token -> Final LayerNorm", "(B, 192)"),
                ("Dropout(0.1) -> Linear(192, 10)", "Logits: (B, 10)"),
            ],
        ),
    ]

    for ax, (title, sub, ec, fc, blocks) in zip(axes, specs):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        outer = FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.96,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor="white", edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(outer)
        ax.text(0.5, 0.945, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=ec)
        ax.text(0.5, 0.905, sub, ha="center", va="center", fontsize=7.3, color=SLATE)

        n = len(blocks)
        top = 0.855
        bottom = 0.045
        gap = 0.022
        bh = (top - bottom - gap * (n - 1)) / n
        for i, (bt, bs) in enumerate(blocks):
            y = top - (i + 1) * bh - i * gap
            box_fc = "#F8FAFC" if i in (0, n - 1) else fc
            _box(ax, 0.06, y, 0.88, bh, bt, bs, fc=box_fc, ec=ec, lw=1.0, fs=7.5)
            if i < n - 1:
                _arrow(ax, 0.5, y, 0.5, y - gap, color=ec)

    plt.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_vaegan_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.3), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left container: Carried-Over ConvVAE (Generator: E + G)
    g_box = FancyBboxPatch(
        (0.015, 0.05), 0.60, 0.88,
        boxstyle="round,pad=0.01,rounding_size=0.022",
        facecolor="#F8FBFD", edgecolor=NAVY, linewidth=1.6,
    )
    ax.add_patch(g_box)
    ax.text(0.315, 0.89, "4. Carried-Over ConvVAE Generator (E + G)  —  3,485,571 Trainable Params",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
    ax.text(0.315, 0.845, "Init: M1 Winner vae_run5_beta4 (beta=4.0, d=128, SHA-256 0bdbc2bd...)  |  Input/Output: [0, 1] RGB",
            ha="center", va="center", fontsize=7.4, color=SLATE)

    # Encoder column
    _box(ax, 0.035, 0.66, 0.24, 0.12, "Input Real Image x", "(B, 3, 64, 64) in [0, 1]", fc="white", ec=NAVY, fs=7.8)
    _box(ax, 0.035, 0.48, 0.24, 0.13, "ConvVAEEncoder", "3x Conv4x4(s=2): 32->64->128\nBN + LeakyReLU(0.2) -> (B, 8192)", fc="#EBF3FA", ec=NAVY, fs=7.4)
    _box(ax, 0.035, 0.29, 0.105, 0.12, "fc_mu", "(B, 128)", fc="#DCEAF7", ec=NAVY, fs=7.4)
    _box(ax, 0.170, 0.29, 0.105, 0.12, "fc_logvar", "clamp[-10,10]", fc="#DCEAF7", ec=NAVY, fs=7.4)
    _box(ax, 0.035, 0.10, 0.24, 0.12, "Reparameterize / Fit", "z = mu + exp(0.5*logvar)*eps\n(eval/gen: TRAIN mu Gaussians)", fc="#FDF7E7", ec=GOLD, fs=7.2)

    _arrow(ax, 0.155, 0.66, 0.155, 0.61)
    _arrow(ax, 0.10, 0.48, 0.09, 0.41)
    _arrow(ax, 0.21, 0.48, 0.22, 0.41)
    _arrow(ax, 0.09, 0.29, 0.12, 0.22)
    _arrow(ax, 0.22, 0.29, 0.19, 0.22)

    # Decoder column
    _box(ax, 0.34, 0.10, 0.25, 0.12, "Latent Expansion", "Linear(128 -> 8192) + ReLU\nReshape -> (B, 128, 8, 8)", fc="#EBF3FA", ec=NAVY, fs=7.3)
    _box(ax, 0.34, 0.29, 0.25, 0.14, "ConvDecoder", "3x ConvTranspose4x4(s=2)\n128->64->32->3 + BN + ReLU", fc="#EBF3FA", ec=NAVY, fs=7.3)
    _box(ax, 0.34, 0.50, 0.25, 0.12, "Sigmoid Output x_hat", "(B, 3, 64, 64) in [0, 1]", fc="white", ec=NAVY, fs=7.8)
    _box(ax, 0.34, 0.67, 0.25, 0.12, "Turn 2 Generator Loss (D frozen)", "L_SSE + beta*KL + lambda*L_adv\n(Zero pretrained VGG/LPIPS)", fc="#EAF6F4", ec=TEAL, fs=7.2)

    _arrow(ax, 0.275, 0.16, 0.34, 0.16, color=NAVY)
    _arrow(ax, 0.465, 0.22, 0.465, 0.29, color=NAVY)
    _arrow(ax, 0.465, 0.43, 0.465, 0.50, color=NAVY)
    _arrow(ax, 0.465, 0.62, 0.465, 0.67, color=TEAL)

    # Right container: Step 4 From-Scratch Discriminator
    d_box = FancyBboxPatch(
        (0.65, 0.05), 0.335, 0.88,
        boxstyle="round,pad=0.01,rounding_size=0.022",
        facecolor="#FDF9F9", edgecolor=RED_ACCENT, linewidth=1.6,
    )
    ax.add_patch(d_box)
    ax.text(0.8175, 0.89, "5. From-Scratch ConvDiscriminator (D)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=RED_ACCENT)
    ax.text(0.8175, 0.845, "2,764,737 Params (SN)  |  Discarded at Inference",
            ha="center", va="center", fontsize=7.4, color=SLATE)

    _box(ax, 0.68, 0.67, 0.275, 0.11, "Input: Real x  OR  Fake x_hat", "(B, 3, 64, 64) in [0, 1]  (detached in Turn 1)", fc="white", ec=RED_ACCENT, fs=7.3)
    _box(ax, 0.68, 0.51, 0.275, 0.11, "SN-Conv4x4 (3->64->128, s=2)", "LeakyReLU(0.2) -> (B, 128, 16, 16)", fc="#FBECEC", ec=RED_ACCENT, fs=7.3)
    _box(ax, 0.68, 0.35, 0.275, 0.11, "SN-Conv4x4 (128->256->512, s=2)", "LeakyReLU(0.2) -> (B, 512, 4, 4)", fc="#FBECEC", ec=RED_ACCENT, fs=7.3)
    _box(ax, 0.68, 0.20, 0.275, 0.10, "Flatten (8192) -> SN-Linear(8192, 1)", "Raw Logit (B, 1)  ->  BCEWithLogitsLoss", fc="#F6DADA", ec=RED_ACCENT, fs=7.2)
    _box(ax, 0.68, 0.08, 0.275, 0.085, "Stabilization: SN + LS(0.9) + TTUR", "lr_G=2e-4, lr_D=1e-4, lam: 0->5 (5 ep)", fc="#FDF7E7", ec=GOLD, fs=7.1)

    _arrow(ax, 0.8175, 0.67, 0.8175, 0.62, color=RED_ACCENT)
    _arrow(ax, 0.8175, 0.51, 0.8175, 0.46, color=RED_ACCENT)
    _arrow(ax, 0.8175, 0.35, 0.8175, 0.30, color=RED_ACCENT)

    # Cross arrow from x_hat to D
    _arrow(ax, 0.596, 0.56, 0.674, 0.72, color=RED_ACCENT)
    ax.text(
        0.635, 0.655, r"$\hat{x}$", ha="center", va="center", fontsize=9.0,
        fontweight="bold", color=RED_ACCENT,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.8),
    )

    plt.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    make_classifiers_diagram(Path("report/assets/fig_arch_classifiers.png"))
    make_vaegan_diagram(Path("report/assets/fig_arch_vaegan.png"))
    print("Generated both architecture diagrams cleanly.")
