"""Publication-grade Step 3 visualizations for CSE473 Milestone 1 (Khalifa).

Generates:
    results/figures/fig4a_latent_map.png
    results/figures/fig4b_overlapping_classes.png
    results/figures/fig4c_latent_traversals.png
    results/figures/fig4d_latent_interpolations.png
    results/figures/fig4_latent_analysis.png (4-panel composite Figure 4)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec


def _to_hwc(img: np.ndarray) -> np.ndarray:
    """Convert CHW float/uint8 or HWC uint8 to HWC float32 clipped to [0, 1]."""
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = arr.astype(np.float32)
    if arr.max() > 1.0 + 1e-3:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _class_colors(n_classes: int) -> List[Any]:
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n_classes)]


def _fmt_alpha(val: float, unit: str = "") -> str:
    s = f"{val:+.2f}".rstrip("0").rstrip(".")
    return f"{s}{unit}"


def _scatter_projection(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    title: str,
    xlabel: str,
    ylabel: str,
    show_legend: bool = False,
) -> None:
    colors = _class_colors(len(class_names))
    for c, name in enumerate(class_names):
        mask = labels == c
        if not np.any(mask):
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.68,
            color=colors[c],
            edgecolors="none",
            label=f"{c}: {name}",
        )
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax.scatter(
            [cx],
            [cy],
            s=115,
            color=colors[c],
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
        )
        ax.text(
            cx,
            cy,
            str(c),
            fontsize=7.5,
            fontweight="bold",
            color="white",
            ha="center",
            va="center",
            zorder=6,
        )

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.6)
    if show_legend:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
            ncol=5,
            fontsize=7.5,
            frameon=True,
            markerscale=1.35,
            columnspacing=0.9,
            handletextpad=0.35,
        )


def plot_latent_map(
    tsne_2d: np.ndarray,
    umap_2d: Optional[np.ndarray],
    pca_2d: np.ndarray,
    pca_var_ratio: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    overlap_summary: Dict[str, Any],
    winner: str,
    latent_dim: int,
    out_path: str | Path,
) -> None:
    """Save Fig. 4a: side-by-side unsupervised 2D projections (t-SNE and UMAP/PCA)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    _scatter_projection(
        axes[0],
        tsne_2d,
        labels,
        class_names,
        title="t-SNE (2D, perplexity=30)",
        xlabel="t-SNE 1",
        ylabel="t-SNE 2",
    )

    if umap_2d is not None:
        _scatter_projection(
            axes[1],
            umap_2d,
            labels,
            class_names,
            title="UMAP (2D, n_neighbors=15, min_dist=0.1)",
            xlabel="UMAP 1",
            ylabel="UMAP 2",
        )
    else:
        ev = float(np.sum(pca_var_ratio[:2]) * 100.0)
        _scatter_projection(
            axes[1],
            pca_2d,
            labels,
            class_names,
            title=f"PCA (2D, {ev:.1f}% variance explained)",
            xlabel=f"PC1 ({pca_var_ratio[0]*100:.1f}%)",
            ylabel=f"PC2 ({pca_var_ratio[1]*100:.1f}%)" if len(pca_var_ratio) > 1 else "PC2",
        )

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        ncol=5,
        fontsize=8.5,
        frameon=True,
        markerscale=1.5,
        bbox_to_anchor=(0.5, 0.02),
    )

    top_pair = overlap_summary["overlapping_pairs"][0]
    fig.suptitle(
        f"Fig. 4a — Unsupervised 2D Latent Maps ({winner}, d={latent_dim}, VAL N={len(labels)})\n"
        f"128-D k-NN purity={overlap_summary['overall_knn_purity']*100:.1f}% | "
        f"Silhouette={overlap_summary['silhouette_overall']:.3f} | "
        f"Top overlap: {top_pair['name_a']} <-> {top_pair['name_b']}",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 0.90))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_overlap_examples(
    val_images_uint8: np.ndarray,
    overlap_summary: Dict[str, Any],
    class_names: Sequence[str],
    out_path: str | Path,
) -> None:
    """Save Fig. 4b: 128-D k-NN neighbor confusion matrix + closest cross-class VAL pairs."""
    knn_pct = overlap_summary["knn_rates"] * 100.0
    top_pairs = overlap_summary["top_overlap_examples"][:3]
    n_pairs = max(1, len(top_pairs))
    n_ex = max((len(p["closest_examples"]) for p in top_pairs), default=1)

    fig = plt.figure(figsize=(15.5, 6.8))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.35], wspace=0.24, figure=fig)

    ax_hm = fig.add_subplot(outer[0, 0])
    im = ax_hm.imshow(knn_pct, cmap="Blues", vmin=0.0, vmax=max(50.0, float(knn_pct.max())))
    n_cls = len(class_names)
    ax_hm.set_xticks(range(n_cls))
    ax_hm.set_yticks(range(n_cls))
    ax_hm.set_xticklabels([f"{i}: {n}" for i, n in enumerate(class_names)], rotation=40, ha="right", fontsize=8)
    ax_hm.set_yticklabels([f"{i}: {n}" for i, n in enumerate(class_names)], fontsize=8)
    ax_hm.set_xlabel(f"Neighbor class (top-{overlap_summary['k']} NN in 128-D)", fontsize=9)
    ax_hm.set_ylabel("Query VAL class", fontsize=9)
    ax_hm.set_title("128-D k-NN Class Neighborhood Matrix (%)", fontsize=10.5, fontweight="bold", pad=8)

    thresh = float(knn_pct.max()) * 0.55
    for i in range(n_cls):
        for j in range(n_cls):
            val = knn_pct[i, j]
            if val >= 2.5 or i == j:
                ax_hm.text(
                    j,
                    i,
                    f"{val:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    color="white" if val > thresh else "#111111",
                    fontweight="bold" if i == j else "normal",
                )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=8)

    right_gs = gridspec.GridSpecFromSubplotSpec(
        n_pairs, n_ex * 2, subplot_spec=outer[0, 1], hspace=0.55, wspace=0.12
    )
    for row_i, pair in enumerate(top_pairs):
        examples = pair["closest_examples"]
        for ex_j in range(n_ex):
            ax_a = fig.add_subplot(right_gs[row_i, 2 * ex_j])
            ax_b = fig.add_subplot(right_gs[row_i, 2 * ex_j + 1])
            if ex_j < len(examples):
                ex = examples[ex_j]
                ax_a.imshow(_to_hwc(val_images_uint8[ex["val_idx_a"]]))
                ax_b.imshow(_to_hwc(val_images_uint8[ex["val_idx_b"]]))
                ax_a.set_title(f"{pair['name_a']}\n#{ex['val_idx_a']}", fontsize=7.2, pad=2)
                ax_b.set_title(
                    f"{pair['name_b']}\n#{ex['val_idx_b']} (d={ex['dist_latent']:.1f})",
                    fontsize=7.2,
                    pad=2,
                )
            ax_a.set_xticks([]); ax_a.set_yticks([])
            ax_b.set_xticks([]); ax_b.set_yticks([])
            if ex_j == 0:
                ax_a.set_ylabel(
                    f"#{row_i + 1}: {pair['name_a']}\n<-> {pair['name_b']}\n"
                    f"(sym={pair['sym_knn_rate']*100:.1f}%)",
                    fontsize=7.8,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=8,
                )

    fig.suptitle(
        "Fig. 4b — Quantitative Latent Class Overlap & Closest Cross-Class VAL Pairs (128-D)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.16)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_latent_traversals(
    traversals: Dict[str, Any],
    base_orig_uint8: np.ndarray,
    base_class_name: str,
    base_idx: int,
    out_path: str | Path,
) -> None:
    """Save Fig. 4c: top-variance latent dimension traversals (-3 to +3)."""
    imgs = traversals["images"]
    alphas = traversals["alphas"]
    effects = traversals["dim_effects"]
    n_dims, n_steps = imgs.shape[:2]
    center_col = int(np.argmin(np.abs(alphas)))

    fig = plt.figure(figsize=(1.45 * (n_steps + 1.4), 1.45 * n_dims + 1.4))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.35, float(n_steps)], wspace=0.18, figure=fig)

    left_gs = gridspec.GridSpecFromSubplotSpec(max(2, n_dims), 1, subplot_spec=outer[0, 0], hspace=0.25)
    ax_orig = fig.add_subplot(left_gs[0:2, 0])
    ax_orig.imshow(_to_hwc(base_orig_uint8))
    ax_orig.set_title(f"Base VAL #{base_idx}\n({base_class_name})", fontsize=8.5, fontweight="bold")
    ax_orig.set_xticks([]); ax_orig.set_yticks([])
    for sp in ax_orig.spines.values():
        sp.set_edgecolor("#1f77b4")
        sp.set_linewidth(1.8)

    if n_dims > 2:
        ax_note = fig.add_subplot(left_gs[2:, 0])
        ax_note.axis("off")
        ax_note.text(
            0.5,
            0.65,
            f"Mode: {traversals['mode']}\n"
            f"1 dim varied per row\n"
            f"Others held fixed at\n"
            f"base VAL code.\n\n"
            f"Gold frame = α = 0\n"
            f"(exact AE rebuild)",
            ha="center",
            va="center",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f4f6f9", edgecolor="#cbd5e1"),
        )

    grid_gs = gridspec.GridSpecFromSubplotSpec(n_dims, n_steps, subplot_spec=outer[0, 1], hspace=0.12, wspace=0.06)
    unit = "σ" if traversals["mode"] != "raw" else ""
    for r in range(n_dims):
        eff = effects[r]
        for c in range(n_steps):
            ax = fig.add_subplot(grid_gs[r, c])
            ax.imshow(_to_hwc(imgs[r, c]))
            ax.set_xticks([]); ax.set_yticks([])
            if c == center_col:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#d97706")
                    sp.set_linewidth(2.0)
            if r == 0:
                lbl = "0 (base)" if c == center_col else _fmt_alpha(float(alphas[c]), unit)
                ax.set_title(lbl, fontsize=8, fontweight="bold" if c == center_col else "normal", pad=5)
            if c == 0:
                ax.set_ylabel(
                    f"z[{eff['dim']}]\nσ={eff['z_std']:.2f}",
                    fontsize=8,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=6,
                )

    fig.suptitle(
        "Fig. 4c — Single-Dimension Latent Traversals Across Top High-Variance Dimensions (-3σ to +3σ)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.90, bottom=0.03)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_latent_interpolations(
    interpolations: List[Dict[str, Any]],
    out_path: str | Path,
) -> None:
    """Save Fig. 4d: linear latent interpolations (1-t)A + tB between different classes."""
    n_rows = len(interpolations)
    n_steps = len(interpolations[0]["ts"])
    n_cols = n_steps + 2
    mid_col = 1 + n_steps // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.35 * n_cols, 2.0 * n_rows + 1.35))
    if n_rows == 1:
        axes = axes[None, :]

    ts = interpolations[0]["ts"]
    for r, item in enumerate(interpolations):
        panels = [_to_hwc(item["orig_a"])] + [_to_hwc(im) for im in item["images_lerp"]] + [_to_hwc(item["orig_b"])]
        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if c in (0, n_cols - 1):
                for sp in ax.spines.values():
                    sp.set_edgecolor("#0f766e" if c == 0 else "#7c3aed")
                    sp.set_linewidth(1.8)
            elif c == mid_col:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#dc2626")
                    sp.set_linewidth(1.8)

            if r == 0:
                if c == 0:
                    col_lbl = "Orig A"
                elif c == n_cols - 1:
                    col_lbl = "Orig B"
                else:
                    col_lbl = f"t={ts[c - 1]:.2g}"
                ax.set_title(
                    col_lbl,
                    fontsize=8.5,
                    fontweight="bold" if c in (0, mid_col, n_cols - 1) else "normal",
                    pad=28,
                )

        ax_mid = axes[r, mid_col]
        row_hdr = (
            f"{item['name_a']} (#{item['val_idx_a']})  ->  {item['name_b']} (#{item['val_idx_b']})   |   "
            f"{item['reason']}  (128-D dist={item['endpoint_latent_dist']:.1f}, "
            f"mid norm={item['lerp_norm_dip']:.2f}x, edge={item['midpoint_edge_ratio']:.2f}x)"
        )
        ax_mid.text(
            0.5,
            1.06,
            row_hdr,
            transform=ax_mid.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1e293b",
        )

    fig.suptitle(
        "Fig. 4d — Linear Latent Interpolations z(t) = (1-t)A + tB Between Distinct Classes "
        "(Red frame = t=0.5 midpoint)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.02, right=0.985, top=0.82, bottom=0.03, hspace=0.58, wspace=0.06)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _panel_header(fig: plt.Figure, cell: gridspec.SubplotSpec, title: str) -> gridspec.SubplotSpec:
    """Split a composite quadrant into a dedicated title band and content area."""
    sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=cell, height_ratios=[0.11, 0.89], hspace=0.08)
    ax_hdr = fig.add_subplot(sub[0, 0])
    ax_hdr.axis("off")
    ax_hdr.text(0.5, 0.5, title, ha="center", va="center", fontsize=11, fontweight="bold")
    return sub[1, 0]


def plot_fig4_composite(
    tsne_2d: np.ndarray,
    umap_2d: Optional[np.ndarray],
    pca_2d: np.ndarray,
    pca_var_ratio: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    overlap_summary: Dict[str, Any],
    val_images_uint8: np.ndarray,
    traversals: Dict[str, Any],
    base_orig_uint8: np.ndarray,
    base_class_name: str,
    interpolations: List[Dict[str, Any]],
    winner: str,
    latent_dim: int,
    out_path: str | Path,
) -> None:
    """Save Fig. 4: 4-panel composite Figure 4 for Milestone 1 report."""
    fig = plt.figure(figsize=(19.0, 14.8))
    outer = gridspec.GridSpec(
        2,
        2,
        height_ratios=[1.0, 1.0],
        width_ratios=[1.0, 1.12],
        hspace=0.46,
        wspace=0.18,
        figure=fig,
    )

    # (a) 2D Latent Map
    ax_map = fig.add_subplot(outer[0, 0])
    if umap_2d is not None:
        coords, proj_name, xl, yl = umap_2d, "UMAP", "UMAP 1", "UMAP 2"
    else:
        coords, proj_name, xl, yl = tsne_2d, "t-SNE", "t-SNE 1", "t-SNE 2"
    _scatter_projection(
        ax_map,
        coords,
        labels,
        class_names,
        title=f"(a) Unsupervised 2D {proj_name} Map of VAL Latents (N={len(labels)}, d={latent_dim})",
        xlabel=xl,
        ylabel=yl,
        show_legend=True,
    )

    # (b) Overlapping Classes & Nearest Cross-Class Examples (top 3 pairs x 2 examples)
    b_body = _panel_header(
        fig,
        outer[0, 1],
        "(b) Most Overlapping Class Pairs (128-D k-NN) & Closest Cross-Class VAL Pairs",
    )
    top_pairs = overlap_summary["top_overlap_examples"][:3]
    n_pairs = max(1, len(top_pairs))
    n_ex_show = 2
    b_gs = gridspec.GridSpecFromSubplotSpec(
        n_pairs, n_ex_show * 2, subplot_spec=b_body, hspace=0.52, wspace=0.14
    )
    for r, pair in enumerate(top_pairs):
        for ex_j in range(n_ex_show):
            ax_a = fig.add_subplot(b_gs[r, 2 * ex_j])
            ax_b = fig.add_subplot(b_gs[r, 2 * ex_j + 1])
            if ex_j < len(pair["closest_examples"]):
                ex = pair["closest_examples"][ex_j]
                ax_a.imshow(_to_hwc(val_images_uint8[ex["val_idx_a"]]))
                ax_b.imshow(_to_hwc(val_images_uint8[ex["val_idx_b"]]))
                ax_a.set_title(f"{pair['name_a']}\n#{ex['val_idx_a']}", fontsize=7.2, pad=2)
                ax_b.set_title(
                    f"{pair['name_b']}\n#{ex['val_idx_b']} (d={ex['dist_latent']:.1f})",
                    fontsize=7.2,
                    pad=2,
                )
            ax_a.set_xticks([]); ax_a.set_yticks([])
            ax_b.set_xticks([]); ax_b.set_yticks([])
            if ex_j == 0:
                ax_a.set_ylabel(
                    f"#{r+1}: {pair['name_a']}\n<-> {pair['name_b']}\n({pair['sym_knn_rate']*100:.1f}% k-NN)",
                    fontsize=7.5,
                    fontweight="bold",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=6,
                )

    # (c) Latent Traversals (top 5 dims)
    c_body = _panel_header(
        fig,
        outer[1, 0],
        f"(c) Single-Dim Latent Traversals (-3σ to +3σ, Base: {base_class_name})",
    )
    t_imgs = traversals["images"][:5]
    t_effs = traversals["dim_effects"][:5]
    alphas = traversals["alphas"]
    n_tdims, n_tsteps = t_imgs.shape[:2]
    center_col = int(np.argmin(np.abs(alphas)))
    c_gs = gridspec.GridSpecFromSubplotSpec(
        n_tdims, n_tsteps + 1, subplot_spec=c_body, hspace=0.14, wspace=0.06
    )
    unit = "σ" if traversals["mode"] != "raw" else ""
    for r in range(n_tdims):
        ax_ref = fig.add_subplot(c_gs[r, 0])
        if r == 0:
            ax_ref.imshow(_to_hwc(base_orig_uint8))
            ax_ref.set_title("Orig", fontsize=7.5, fontweight="bold", pad=3)
            for sp in ax_ref.spines.values():
                sp.set_edgecolor("#1f77b4"); sp.set_linewidth(1.5)
        else:
            ax_ref.axis("off")
        ax_ref.set_xticks([]); ax_ref.set_yticks([])
        ax_ref.text(
            -0.08,
            0.5,
            f"z[{t_effs[r]['dim']}] (σ={t_effs[r]['z_std']:.1f})",
            transform=ax_ref.transAxes,
            ha="right",
            va="center",
            fontsize=7.5,
            fontweight="bold",
        )
        for c in range(n_tsteps):
            ax = fig.add_subplot(c_gs[r, c + 1])
            ax.imshow(_to_hwc(t_imgs[r, c]))
            ax.set_xticks([]); ax.set_yticks([])
            if c == center_col:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#d97706"); sp.set_linewidth(1.8)
            if r == 0:
                lbl = "0" if c == center_col else _fmt_alpha(float(alphas[c]), unit)
                ax.set_title(lbl, fontsize=7.2, fontweight="bold" if c == center_col else "normal", pad=3)

    # (d) Linear Latent Interpolations (4 pairs)
    d_body = _panel_header(
        fig,
        outer[1, 1],
        "(d) Linear Latent Interpolations (1-t)A + tB Across Classes",
    )
    n_irows = len(interpolations)
    n_isteps = len(interpolations[0]["ts"])
    n_icols = n_isteps + 2
    mid_col = 1 + n_isteps // 2
    d_gs = gridspec.GridSpecFromSubplotSpec(
        n_irows, n_icols, subplot_spec=d_body, hspace=0.62, wspace=0.06
    )
    ts = interpolations[0]["ts"]
    for r, item in enumerate(interpolations):
        panels = [_to_hwc(item["orig_a"])] + [_to_hwc(im) for im in item["images_lerp"]] + [_to_hwc(item["orig_b"])]
        for c, im in enumerate(panels):
            ax = fig.add_subplot(d_gs[r, c])
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if c in (0, n_icols - 1):
                for sp in ax.spines.values():
                    sp.set_edgecolor("#0f766e" if c == 0 else "#7c3aed"); sp.set_linewidth(1.5)
            elif c == mid_col:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#dc2626"); sp.set_linewidth(1.6)
            if r == 0:
                lbl = "A" if c == 0 else ("B" if c == n_icols - 1 else f"{ts[c-1]:.2g}")
                ax.set_title(lbl, fontsize=7.2, fontweight="bold" if c in (0, mid_col, n_icols - 1) else "normal", pad=22)
            if c == mid_col:
                ax.text(
                    0.5,
                    1.07,
                    f"{item['name_a']} -> {item['name_b']} ({item['reason']}, norm={item['lerp_norm_dip']:.2f}x, edge={item['midpoint_edge_ratio']:.2f}x)",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                )

    fig.suptitle(
        f"Fig. 4 — Step 3 Latent Space Analysis & Interpretability ({winner}, d={latent_dim}, VAL N={len(labels)})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.04)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
