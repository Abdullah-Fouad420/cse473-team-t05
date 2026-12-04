"""Step 3 latent space analysis & interpretability for CSE473 Milestone 1 (Khalifa).

Strictly evaluates the chosen Autoencoder on the VAL split only (TEST is never
loaded or accessed). Class labels are used solely to color visualizations and
measure neighborhood/cluster overlap — never to fit projections.

Usage:
    python -m src.analysis.latent_space --data data/dataset_64x64.npz --ckpt-dir checkpoints
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score

from src.models.autoencoder import ConvAutoencoder
from src.utils.tracking import compute_sha256

DATASET_SHA256 = "00f59c6191e2a799df8da5a2955e9c25938e541a543d1578c6ee4967e003904a"


def load_class_names(config_path: str | Path = "configs/base.yaml") -> List[str]:
    """Load ordered Team T05 class names from configs/base.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    classes = cfg["data"]["classes"]
    return [classes[k]["name"] for k in sorted(classes.keys(), key=lambda x: int(x))]


def resolve_winner(
    selection_path: str | Path = "results/ae_selection.json",
    runs_dir: str | Path = "results/runs",
) -> Tuple[str, Dict[str, Any]]:
    """Read the pre-selected Step 2 winner run ID and its full run log."""
    with open(selection_path, "r", encoding="utf-8") as f:
        sel = json.load(f)
    winner = sel["winner"]
    run_path = Path(runs_dir) / f"{winner}.json"
    with open(run_path, "r", encoding="utf-8") as f:
        run_log = json.load(f)
    return winner, run_log


def verify_checkpoint_sha256(
    ckpt_path: str | Path,
    run_id: str,
    checkpoints_csv: str | Path = "results/checkpoints.csv",
) -> str:
    """Compute SHA-256 of ckpt_path and verify it matches results/checkpoints.csv."""
    ckpt_path = Path(ckpt_path)
    actual = compute_sha256(ckpt_path)
    csv_path = Path(checkpoints_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Checkpoints manifest not found: {csv_path}")

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    matches = [r for r in rows if r.get("run_id") == run_id]
    if len(matches) > 1:
        narrowed = [
            r for r in matches
            if ckpt_path.name in (r.get("checkpoint", ""), r.get("filename", ""))
            or r.get("checkpoint", "").endswith(ckpt_path.name)
        ]
        if narrowed:
            matches = narrowed

    if not matches:
        raise ValueError(f"Run {run_id!r} not found in {csv_path}")

    expected = matches[0]["sha256"].strip()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {run_id} ({ckpt_path}): "
            f"expected {expected}, got {actual}"
        )
    return actual


def load_winner_autoencoder(
    ckpt_path: str | Path,
    latent_dim: int,
    channels: Sequence[int] = (32, 64, 128),
    device: str = "cpu",
) -> ConvAutoencoder:
    """Instantiate ConvAutoencoder, restore checkpoint weights, and freeze in eval mode."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    if "model_state_dict" in ckpt and ckpt["model_state_dict"] is not None:
        state = ckpt["model_state_dict"]
    elif "model" in ckpt and ckpt["model"] is not None:
        state = ckpt["model"]
    else:
        raise KeyError("Checkpoint missing both 'model_state_dict' and 'model' keys.")

    model = ConvAutoencoder(latent_dim=int(latent_dim), channels=tuple(channels))
    model.load_state_dict(state)
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def load_val_split(
    npz_path: str | Path,
    expected_sha256: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load ONLY VAL images (N,64,64,3 uint8) and labels (N, int64). Never reads TEST."""
    npz_path = Path(npz_path)
    if expected_sha256 is not None:
        actual = compute_sha256(npz_path)
        if actual != expected_sha256:
            raise ValueError(
                f"Dataset SHA-256 mismatch for {npz_path}: "
                f"expected {expected_sha256}, got {actual}"
            )
    with np.load(npz_path, allow_pickle=False) as d:
        val_images = np.array(d["val_images"], dtype=np.uint8, copy=True)
        val_labels = np.array(d["val_labels"], dtype=np.int64, copy=True)
    return val_images, val_labels


@torch.no_grad()
def extract_val_latents(
    model: ConvAutoencoder,
    val_images_uint8: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Encode VAL images in [0,1] scale with model.eval() and verify clean VAL MSE/PSNR."""
    model.eval()
    zs: List[np.ndarray] = []
    se = 0.0
    n_vals = 0

    for i in range(0, len(val_images_uint8), batch_size):
        batch_np = val_images_uint8[i : i + batch_size]
        x = (
            torch.from_numpy(np.ascontiguousarray(batch_np.transpose(0, 3, 1, 2)))
            .to(device)
            .float()
            .div_(255.0)
        )
        z = model.encode(x)
        x_hat = model.decode(z)
        se += torch.nn.functional.mse_loss(x_hat, x, reduction="sum").item()
        n_vals += x.numel()
        zs.append(z.cpu().numpy())

    val_mse = se / max(n_vals, 1)
    val_psnr_db = 10.0 * math.log10(1.0 / max(val_mse, 1e-12))
    return {
        "z": np.concatenate(zs, axis=0).astype(np.float32),
        "val_mse": float(val_mse),
        "val_psnr_db": float(val_psnr_db),
    }


def compute_latent_stats(z: np.ndarray) -> Dict[str, Any]:
    """Compute per-dimension statistics, variance ranking, norms, and PCA spectrum."""
    z64 = np.asarray(z, dtype=np.float64)
    mean = z64.mean(axis=0)
    std = z64.std(axis=0)
    var = z64.var(axis=0)
    var_order = np.argsort(var)[::-1]

    norms = np.linalg.norm(z64, axis=1)
    centered = z64 - mean[None, :]
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    eigvals = (s ** 2) / max(len(z64) - 1, 1)
    eig_sum = float(eigvals.sum())
    explained_ratio = eigvals / max(eig_sum, 1e-12)
    effective_dim_pr = (eig_sum ** 2) / max(float((eigvals ** 2).sum()), 1e-12)

    pca_cumvar = {}
    cum = np.cumsum(explained_ratio)
    for k in (2, 10, 32, 64):
        if k <= len(cum):
            pca_cumvar[str(k)] = float(cum[k - 1])

    median_std = float(np.median(std))
    n_near_dead = int(np.sum(std < 0.05 * median_std)) if median_std > 0 else int(z64.shape[1])

    return {
        "n_samples": int(z64.shape[0]),
        "latent_dim": int(z64.shape[1]),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "var": var.astype(np.float32),
        "min": z64.min(axis=0).astype(np.float32),
        "max": z64.max(axis=0).astype(np.float32),
        "q05": np.quantile(z64, 0.05, axis=0).astype(np.float32),
        "q95": np.quantile(z64, 0.95, axis=0).astype(np.float32),
        "var_order": var_order.astype(np.int64),
        "l2_norm_mean": float(norms.mean()),
        "l2_norm_std": float(norms.std()),
        "l2_norm_min": float(norms.min()),
        "l2_norm_max": float(norms.max()),
        "median_dim_std": median_std,
        "n_near_dead_dims": n_near_dead,
        "effective_dim_pr": float(effective_dim_pr),
        "pca_cumvar": pca_cumvar,
    }


def compute_pca_2d(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit unsupervised 2D PCA projection on latent matrix z."""
    n_comp = min(2, z.shape[0], z.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(z)
    return coords.astype(np.float32), pca.explained_variance_ratio_.astype(np.float32)


def compute_tsne_2d(
    z: np.ndarray,
    perplexity: float = 30.0,
    seed: int = 42,
    pca_pre_dim: int = 50,
) -> np.ndarray:
    """Fit unsupervised 2D t-SNE (with optional PCA pre-reduction) on latent matrix z."""
    n_samples, n_dims = z.shape
    z_in = z
    n_pre = min(pca_pre_dim, n_samples - 1, n_dims)
    if n_dims > n_pre >= 2:
        z_in = PCA(n_components=n_pre, random_state=seed).fit_transform(z)

    max_valid_perp = max(1.0, (n_samples - 1) / 3.0 - 1e-3)
    eff_perp = min(float(perplexity), max_valid_perp)
    if n_samples > 16:
        eff_perp = max(5.0, eff_perp)

    tsne = TSNE(
        n_components=2,
        perplexity=eff_perp,
        init="pca" if n_samples > 2 else "random",
        learning_rate="auto",
        max_iter=1000,
        random_state=seed,
    )
    return tsne.fit_transform(z_in).astype(np.float32)


def compute_umap_2d(
    z: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 42,
) -> Optional[np.ndarray]:
    """Fit unsupervised 2D UMAP projection on latent matrix z (returns None if missing)."""
    try:
        import umap  # type: ignore
    except ImportError:
        return None

    n_eff = max(2, min(int(n_neighbors), z.shape[0] - 1))
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_eff,
        min_dist=float(min_dist),
        metric="euclidean",
        random_state=seed,
    )
    return np.asarray(reducer.fit_transform(z), dtype=np.float32)


def _pairwise_euclidean(a: np.ndarray, b: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact pairwise Euclidean distance matrix without requiring extra SciPy imports."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = a64 if b is None else np.asarray(b, dtype=np.float64)
    a_sq = np.sum(a64 * a64, axis=1, keepdims=True)
    b_sq = np.sum(b64 * b64, axis=1, keepdims=True).T
    sq = np.maximum(a_sq + b_sq - 2.0 * (a64 @ b64.T), 0.0)
    return np.sqrt(sq)


def analyze_class_overlap(
    z: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    k: int = 10,
    top_pairs: int = 3,
    examples_per_pair: int = 3,
) -> Dict[str, Any]:
    """Quantify class separation & overlap in the full latent space (not 2D map)."""
    n_samples = len(labels)
    n_classes = len(class_names)
    k_eff = min(int(k), n_samples - 1)

    dists = _pairwise_euclidean(z)
    np.fill_diagonal(dists, np.inf)
    nn_order = np.argsort(dists, axis=1)
    nn_k = nn_order[:, :k_eff]

    nn1_dists = dists[np.arange(n_samples), nn_order[:, 0]]
    median_val_1nn_dist = float(np.median(nn1_dists))

    knn_counts = np.zeros((n_classes, n_classes), dtype=np.int64)
    for i in range(n_samples):
        c_true = int(labels[i])
        for nb in nn_k[i]:
            knn_counts[c_true, int(labels[nb])] += 1

    row_sums = np.maximum(knn_counts.sum(axis=1, keepdims=True), 1)
    knn_rates = knn_counts / row_sums

    overall_1nn_purity = float(np.mean(labels[nn_order[:, 0]] == labels))
    overall_knn_purity = float(np.mean(labels[nn_k] == labels[:, None]))

    sil_samples = silhouette_samples(z, labels, metric="euclidean")
    sil_overall = float(silhouette_score(z, labels, metric="euclidean"))

    centroids = np.zeros((n_classes, z.shape[1]), dtype=np.float64)
    class_medoids: Dict[int, int] = {}
    per_class: List[Dict[str, Any]] = []

    for c in range(n_classes):
        mask = labels == c
        idxs = np.flatnonzero(mask)
        c_vecs = z[idxs].astype(np.float64)
        cent = c_vecs.mean(axis=0)
        centroids[c] = cent
        d_to_cent = np.linalg.norm(c_vecs - cent[None, :], axis=1)
        medoid_idx = int(idxs[int(np.argmin(d_to_cent))])
        class_medoids[c] = medoid_idx

        per_class.append(
            {
                "label": c,
                "class_name": class_names[c],
                "count": int(len(idxs)),
                "purity_1nn": float(np.mean(labels[nn_order[idxs, 0]] == c)),
                "purity_knn": float(knn_rates[c, c]),
                "silhouette": float(np.mean(sil_samples[idxs])),
                "intra_spread_rms": float(np.sqrt(np.mean(np.sum((c_vecs - cent) ** 2, axis=1)))),
                "medoid_val_idx": medoid_idx,
            }
        )

    global_mean = z.astype(np.float64).mean(axis=0)
    global_medoid_idx = int(np.argmin(np.linalg.norm(z.astype(np.float64) - global_mean[None, :], axis=1)))

    centroid_dists = _pairwise_euclidean(centroids)
    cent_norms = np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    cent_unit = centroids / cent_norms
    centroid_cos = cent_unit @ cent_unit.T

    pair_records: List[Dict[str, Any]] = []
    for a in range(n_classes):
        for b in range(a + 1, n_classes):
            sym_rate = 0.5 * (float(knn_rates[a, b]) + float(knn_rates[b, a]))
            pair_records.append(
                {
                    "class_a": a,
                    "class_b": b,
                    "name_a": class_names[a],
                    "name_b": class_names[b],
                    "sym_knn_rate": sym_rate,
                    "rate_a_to_b": float(knn_rates[a, b]),
                    "rate_b_to_a": float(knn_rates[b, a]),
                    "count_a_to_b": int(knn_counts[a, b]),
                    "count_b_to_a": int(knn_counts[b, a]),
                    "centroid_dist": float(centroid_dists[a, b]),
                    "centroid_cosine": float(centroid_cos[a, b]),
                }
            )

    overlapping_pairs = sorted(
        pair_records,
        key=lambda r: (-r["sym_knn_rate"], r["centroid_dist"]),
    )
    separated_pairs = sorted(
        pair_records,
        key=lambda r: (-r["centroid_dist"], r["sym_knn_rate"]),
    )

    top_overlap_examples: List[Dict[str, Any]] = []
    for pair in overlapping_pairs[:top_pairs]:
        a, b = pair["class_a"], pair["class_b"]
        idx_a = np.flatnonzero(labels == a)
        idx_b = np.flatnonzero(labels == b)
        sub_d = dists[np.ix_(idx_a, idx_b)]
        flat_order = np.argsort(sub_d, axis=None)
        used_a, used_b = set(), set()
        examples = []
        for flat_i in flat_order:
            ra, rb = divmod(int(flat_i), len(idx_b))
            ia, ib = int(idx_a[ra]), int(idx_b[rb])
            if ia in used_a or ib in used_b:
                continue
            used_a.add(ia)
            used_b.add(ib)
            examples.append(
                {
                    "val_idx_a": ia,
                    "val_idx_b": ib,
                    "dist_latent": float(sub_d[ra, rb]),
                }
            )
            if len(examples) >= examples_per_pair:
                break
        top_overlap_examples.append({**pair, "closest_examples": examples})

    return {
        "k": k_eff,
        "overall_1nn_purity": overall_1nn_purity,
        "overall_knn_purity": overall_knn_purity,
        "silhouette_overall": sil_overall,
        "median_val_1nn_dist": median_val_1nn_dist,
        "knn_counts": knn_counts,
        "knn_rates": knn_rates,
        "centroid_dists": centroid_dists,
        "centroid_cosine": centroid_cos,
        "per_class": per_class,
        "class_medoids": class_medoids,
        "global_medoid_idx": global_medoid_idx,
        "overlapping_pairs": overlapping_pairs,
        "separated_pairs": separated_pairs,
        "top_overlap_examples": top_overlap_examples,
    }


@torch.no_grad()
def compute_latent_traversals(
    model: ConvAutoencoder,
    z_base: np.ndarray,
    dim_indices: Sequence[int],
    z_mean: np.ndarray,
    z_std: np.ndarray,
    alphas: Optional[np.ndarray] = None,
    mode: str = "std_offset",
    device: str = "cpu",
) -> Dict[str, Any]:
    """Sweep one latent dimension at a time over [-3, +3] and decode reconstructions."""
    if alphas is None:
        alphas = np.linspace(-3.0, 3.0, 9, dtype=np.float32)
    else:
        alphas = np.asarray(alphas, dtype=np.float32)

    z_base = np.asarray(z_base, dtype=np.float32).reshape(-1)
    z_mean = np.asarray(z_mean, dtype=np.float32).reshape(-1)
    z_std = np.asarray(z_std, dtype=np.float32).reshape(-1)
    dim_list = [int(d) for d in dim_indices]

    if mode not in {"std_offset", "std_mean", "raw"}:
        raise ValueError(f"Unsupported traversal mode: {mode!r}")

    anchor = z_mean if mode == "std_mean" else z_base
    rows = []
    for d in dim_list:
        for a in alphas:
            z_mod = anchor.copy()
            if mode == "raw":
                z_mod[d] = float(a)
            else:
                z_mod[d] = float(anchor[d] + a * z_std[d])
            rows.append(z_mod)

    z_grid = np.stack(rows, axis=0)
    model.eval()
    decoded = []
    bs = 128
    for i in range(0, len(z_grid), bs):
        zt = torch.from_numpy(z_grid[i : i + bs]).to(device)
        decoded.append(model.decode(zt).clamp(0.0, 1.0).cpu().numpy())
    imgs = np.concatenate(decoded, axis=0).reshape(
        len(dim_list), len(alphas), 3, 64, 64
    )

    dim_effects = []
    for i, d in enumerate(dim_list):
        img_neg = imgs[i, 0]
        img_pos = imgs[i, -1]
        diff = img_pos - img_neg
        dr, dg, db = (float(diff[c].mean()) for c in range(3))
        dlum = 0.299 * dr + 0.587 * dg + 0.114 * db
        dim_effects.append(
            {
                "dim": d,
                "z_std": float(z_std[d]),
                "z_base": float(z_base[d]),
                "endpoint_l2": float(np.linalg.norm(diff)),
                "endpoint_rmse": float(np.sqrt(np.mean(diff ** 2))),
                "delta_rgb": [round(dr, 4), round(dg, 4), round(db, 4)],
                "delta_luminance": round(dlum, 4),
            }
        )

    return {
        "mode": mode,
        "dim_indices": dim_list,
        "alphas": alphas,
        "z_grid": z_grid.reshape(len(dim_list), len(alphas), -1),
        "images": imgs,
        "dim_effects": dim_effects,
    }


@torch.no_grad()
def compute_traversal_population_sensitivity(
    model: ConvAutoencoder,
    z_val: np.ndarray,
    dim_indices: Sequence[int],
    z_std: np.ndarray,
    n_probe: int = 64,
    sigma_span: float = 3.0,
    seed: int = 42,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """Measure average visual shift across a sample of VAL images when perturbing each dim."""
    rng = np.random.default_rng(seed)
    n_sel = min(int(n_probe), len(z_val))
    idxs = rng.choice(len(z_val), size=n_sel, replace=False)
    z_sub = np.asarray(z_val[idxs], dtype=np.float32)

    model.eval()
    results = []
    for d in [int(x) for x in dim_indices]:
        z_neg = z_sub.copy()
        z_pos = z_sub.copy()
        delta = float(sigma_span * z_std[d])
        z_neg[:, d] -= delta
        z_pos[:, d] += delta

        img_neg = model.decode(torch.from_numpy(z_neg).to(device)).clamp(0, 1).cpu().numpy()
        img_pos = model.decode(torch.from_numpy(z_pos).to(device)).clamp(0, 1).cpu().numpy()
        diff = img_pos - img_neg
        rmse = float(np.mean(np.sqrt(np.mean(diff ** 2, axis=(1, 2, 3)))))
        dr, dg, db = (float(diff[:, c].mean()) for c in range(3))
        dlum = 0.299 * dr + 0.587 * dg + 0.114 * db
        results.append(
            {
                "dim": d,
                "z_std": float(z_std[d]),
                "mean_endpoint_rmse": round(rmse, 4),
                "mean_delta_rgb": [round(dr, 4), round(dg, 4), round(db, 4)],
                "mean_delta_luminance": round(dlum, 4),
            }
        )
    return results


def linear_interpolate(
    z_a: np.ndarray,
    z_b: np.ndarray,
    n_steps: int = 9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Linear latent interpolation (1 - t) * z_a + t * z_b for t in [0, 1]."""
    ts = np.linspace(0.0, 1.0, int(n_steps), dtype=np.float32)
    za = np.asarray(z_a, dtype=np.float32).reshape(1, -1)
    zb = np.asarray(z_b, dtype=np.float32).reshape(1, -1)
    path = (1.0 - ts[:, None]) * za + ts[:, None] * zb
    return ts, path.astype(np.float32)


def slerp_interpolate(
    z_a: np.ndarray,
    z_b: np.ndarray,
    n_steps: int = 9,
) -> Tuple[np.ndarray, np.ndarray]:
    """Spherical linear interpolation (with magnitude interpolation and small-angle fallback)."""
    ts = np.linspace(0.0, 1.0, int(n_steps), dtype=np.float64)
    za = np.asarray(z_a, dtype=np.float64).reshape(-1)
    zb = np.asarray(z_b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(za))
    nb = float(np.linalg.norm(zb))
    if na < 1e-8 or nb < 1e-8:
        return linear_interpolate(za, zb, n_steps=n_steps)

    ua = za / na
    ub = zb / nb
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    if sin_omega < 1e-6:
        return linear_interpolate(za, zb, n_steps=n_steps)

    path = []
    for t in ts:
        w0 = math.sin((1.0 - t) * omega) / sin_omega
        w1 = math.sin(t * omega) / sin_omega
        u_t = w0 * ua + w1 * ub
        r_t = (1.0 - t) * na + t * nb
        path.append(r_t * u_t)
    return ts.astype(np.float32), np.stack(path, axis=0).astype(np.float32)


def select_interpolation_pairs(
    overlap_summary: Dict[str, Any],
    class_names: Sequence[str],
) -> List[Tuple[int, int, str]]:
    """Choose 4 diverse cross-class pairs: overlap, contrasting (x2), and most distant."""
    pairs: List[Tuple[int, int, str]] = []
    seen = set()

    def _add(a: int, b: int, reason: str) -> None:
        key = (min(a, b), max(a, b))
        if a != b and key not in seen:
            seen.add(key)
            pairs.append((a, b, reason))

    if overlap_summary["overlapping_pairs"]:
        top = overlap_summary["overlapping_pairs"][0]
        _add(top["class_a"], top["class_b"], "Most overlapping")

    name_to_id = {n.lower(): i for i, n in enumerate(class_names)}
    if "peacock" in name_to_id and "fire engine" in name_to_id:
        _add(name_to_id["peacock"], name_to_id["fire engine"], "Contrasting color/shape")
    if "geyser" in name_to_id and "box turtle" in name_to_id:
        _add(name_to_id["geyser"], name_to_id["box turtle"], "Scene vs textured object")

    if overlap_summary["separated_pairs"]:
        far = overlap_summary["separated_pairs"][0]
        _add(far["class_a"], far["class_b"], "Most distant centroids")

    # Fallback if synthetic test uses fewer/custom class names
    for cand in overlap_summary["separated_pairs"] + overlap_summary["overlapping_pairs"]:
        if len(pairs) >= 4:
            break
        _add(cand["class_a"], cand["class_b"], "Cross-class pair")

    return pairs[:4]


def _edge_energy(img_chw: np.ndarray) -> float:
    """Mean finite-difference spatial gradient magnitude as a sharpness proxy."""
    dx = np.diff(img_chw, axis=2)
    dy = np.diff(img_chw, axis=1)
    gx = float(np.mean(np.abs(dx)))
    gy = float(np.mean(np.abs(dy)))
    return 0.5 * (gx + gy)


@torch.no_grad()
def compute_interpolations(
    model: ConvAutoencoder,
    z_val: np.ndarray,
    val_images_uint8: np.ndarray,
    val_labels: np.ndarray,
    class_names: Sequence[str],
    overlap_summary: Dict[str, Any],
    n_steps: int = 9,
    device: str = "cpu",
) -> List[Dict[str, Any]]:
    """Compute cross-class LERP (and SLERP comparison) plus off-manifold gap diagnostics."""
    model.eval()
    pairs = select_interpolation_pairs(overlap_summary, class_names)
    class_medoids = overlap_summary["class_medoids"]
    median_1nn = max(float(overlap_summary["median_val_1nn_dist"]), 1e-8)
    z_val64 = np.asarray(z_val, dtype=np.float64)

    results = []
    for cls_a, cls_b, reason in pairs:
        idx_a = int(class_medoids[cls_a])
        idx_b = int(class_medoids[cls_b])
        z_a = z_val[idx_a]
        z_b = z_val[idx_b]

        ts, z_lerp = linear_interpolate(z_a, z_b, n_steps=n_steps)
        _, z_slerp = slerp_interpolate(z_a, z_b, n_steps=n_steps)

        imgs_lerp = (
            model.decode(torch.from_numpy(z_lerp).to(device)).clamp(0.0, 1.0).cpu().numpy()
        )
        imgs_slerp = (
            model.decode(torch.from_numpy(z_slerp).to(device)).clamp(0.0, 1.0).cpu().numpy()
        )

        mid_i = len(ts) // 2
        z_mid_lerp = z_lerp[mid_i].astype(np.float64)
        z_mid_slerp = z_slerp[mid_i].astype(np.float64)

        d_mid_lerp = np.linalg.norm(z_val64 - z_mid_lerp[None, :], axis=1)
        nearest_lerp_idx = int(np.argmin(d_mid_lerp))
        mid_nn_lerp = float(d_mid_lerp[nearest_lerp_idx])

        d_mid_slerp = np.linalg.norm(z_val64 - z_mid_slerp[None, :], axis=1)
        mid_nn_slerp = float(np.min(d_mid_slerp))

        mean_end_norm = max(0.5 * (float(np.linalg.norm(z_a)) + float(np.linalg.norm(z_b))), 1e-8)
        lerp_norm_dip = float(np.linalg.norm(z_mid_lerp)) / mean_end_norm
        slerp_norm_ratio = float(np.linalg.norm(z_mid_slerp)) / mean_end_norm

        end_edge = max(0.5 * (_edge_energy(imgs_lerp[0]) + _edge_energy(imgs_lerp[-1])), 1e-8)
        lerp_edge_ratio = _edge_energy(imgs_lerp[mid_i]) / end_edge
        slerp_edge_ratio = _edge_energy(imgs_slerp[mid_i]) / end_edge

        results.append(
            {
                "class_a": int(cls_a),
                "class_b": int(cls_b),
                "name_a": class_names[cls_a],
                "name_b": class_names[cls_b],
                "reason": reason,
                "val_idx_a": idx_a,
                "val_idx_b": idx_b,
                "orig_a": val_images_uint8[idx_a],
                "orig_b": val_images_uint8[idx_b],
                "ts": ts,
                "images_lerp": imgs_lerp,
                "images_slerp": imgs_slerp,
                "endpoint_latent_dist": float(np.linalg.norm(z_a - z_b)),
                "midpoint_nn_dist": mid_nn_lerp,
                "midpoint_gap_ratio": mid_nn_lerp / median_1nn,
                "slerp_midpoint_nn_dist": mid_nn_slerp,
                "slerp_midpoint_gap_ratio": mid_nn_slerp / median_1nn,
                "midpoint_nearest_val_idx": nearest_lerp_idx,
                "midpoint_nearest_class": class_names[int(val_labels[nearest_lerp_idx])],
                "lerp_norm_dip": lerp_norm_dip,
                "slerp_norm_ratio": slerp_norm_ratio,
                "midpoint_edge_ratio": lerp_edge_ratio,
                "slerp_midpoint_edge_ratio": slerp_edge_ratio,
            }
        )
    return results


def _build_json_summary(
    winner: str,
    run_log: Dict[str, Any],
    ckpt_path: Path,
    ckpt_sha256: Optional[str],
    val_res: Dict[str, Any],
    stats: Dict[str, Any],
    pca_var_ratio: np.ndarray,
    umap_available: bool,
    overlap: Dict[str, Any],
    base_idx: int,
    base_label: int,
    class_names: Sequence[str],
    traversals: Dict[str, Any],
    pop_sensitivity: List[Dict[str, Any]],
    interpolations: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Serialize quantitative Step 3 metrics cleanly without storing large pixel/embedding arrays."""
    top_k = len(traversals["dim_indices"])
    top_dims_summary = []
    for rank, (eff, pop) in enumerate(zip(traversals["dim_effects"], pop_sensitivity), start=1):
        d = eff["dim"]
        top_dims_summary.append(
            {
                "variance_rank": rank,
                "dim": d,
                "mean": round(float(stats["mean"][d]), 4),
                "std": round(float(stats["std"][d]), 4),
                "var": round(float(stats["var"][d]), 4),
                "q05": round(float(stats["q05"][d]), 4),
                "q95": round(float(stats["q95"][d]), 4),
                "base_image_effect": eff,
                "population_64_effect": pop,
            }
        )

    interp_summary = [
        {
            "pair": f"{item['name_a']} -> {item['name_b']}",
            "reason": item["reason"],
            "val_idx_a": item["val_idx_a"],
            "val_idx_b": item["val_idx_b"],
            "endpoint_latent_dist": round(item["endpoint_latent_dist"], 3),
            "midpoint_nn_dist": round(item["midpoint_nn_dist"], 3),
            "midpoint_gap_ratio": round(item["midpoint_gap_ratio"], 3),
            "slerp_midpoint_nn_dist": round(item["slerp_midpoint_nn_dist"], 3),
            "slerp_midpoint_gap_ratio": round(item["slerp_midpoint_gap_ratio"], 3),
            "midpoint_nearest_class": item["midpoint_nearest_class"],
            "lerp_norm_dip": round(item["lerp_norm_dip"], 4),
            "slerp_norm_ratio": round(item["slerp_norm_ratio"], 4),
            "midpoint_edge_ratio": round(item["midpoint_edge_ratio"], 4),
            "slerp_midpoint_edge_ratio": round(item["slerp_midpoint_edge_ratio"], 4),
        }
        for item in interpolations
    ]

    return {
        "model": {
            "run_id": winner,
            "latent_dim": int(run_log["config"]["latent_dim"]),
            "channels": list(run_log["config"]["channels"]),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
            "logged_val_mse": run_log.get("final_val_mse"),
            "recomputed_val_mse": round(val_res["val_mse"], 6),
            "recomputed_val_psnr_db": round(val_res["val_psnr_db"], 2),
        },
        "val_split": {
            "n_samples": stats["n_samples"],
            "n_classes": len(class_names),
            "class_names": list(class_names),
        },
        "latent_stats": {
            "dim_std_min": round(float(stats["std"].min()), 4),
            "dim_std_median": round(stats["median_dim_std"], 4),
            "dim_std_max": round(float(stats["std"].max()), 4),
            "n_near_dead_dims": stats["n_near_dead_dims"],
            "l2_norm_mean": round(stats["l2_norm_mean"], 3),
            "l2_norm_std": round(stats["l2_norm_std"], 3),
            "l2_norm_min": round(stats["l2_norm_min"], 3),
            "l2_norm_max": round(stats["l2_norm_max"], 3),
            "effective_dim_pr": round(stats["effective_dim_pr"], 2),
            "pca_cumvar": {k: round(v, 4) for k, v in stats["pca_cumvar"].items()},
            "pca_2d_explained_ratio": [round(float(x), 4) for x in pca_var_ratio],
            "umap_available": umap_available,
        },
        "overlap_128d": {
            "k": overlap["k"],
            "overall_1nn_purity": round(overlap["overall_1nn_purity"], 4),
            "overall_knn_purity": round(overlap["overall_knn_purity"], 4),
            "silhouette_overall": round(overlap["silhouette_overall"], 4),
            "median_val_1nn_dist": round(overlap["median_val_1nn_dist"], 3),
            "per_class": overlap["per_class"],
            "top_overlapping_pairs": overlap["top_overlap_examples"],
            "top_separated_pairs": overlap["separated_pairs"][:5],
        },
        "traversal": {
            "mode": traversals["mode"],
            "alphas": [round(float(a), 3) for a in traversals["alphas"]],
            "base_val_idx": int(base_idx),
            "base_class": class_names[base_label],
            "top_k_dims": top_k,
            "dims": top_dims_summary,
        },
        "interpolations": interp_summary,
    }


def run_step3_analysis(
    data_path: str | Path,
    ckpt_dir: str | Path,
    config_path: str | Path = "configs/base.yaml",
    selection_path: str | Path = "results/ae_selection.json",
    runs_dir: str | Path = "results/runs",
    checkpoints_csv: str | Path = "results/checkpoints.csv",
    results_dir: str | Path = "results",
    n_traversal_dims: int = 6,
    traversal_steps: int = 9,
    traversal_mode: str = "std_offset",
    interp_steps: int = 9,
    base_class: Optional[int] = None,
    seed: int = 42,
    device: Optional[str] = None,
    skip_hash_check: bool = False,
) -> Dict[str, Any]:
    """Run full Step 3 latent space analysis, generate Fig. 4 panels, and save JSON report."""
    from src.analysis.visualize import (
        plot_fig4_composite,
        plot_latent_interpolations,
        plot_latent_map,
        plot_latent_traversals,
        plot_overlap_examples,
    )

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    class_names = load_class_names(config_path)
    winner, run_log = resolve_winner(selection_path, runs_dir)
    cfg = run_log["config"]

    ckpt_path = Path(ckpt_dir) / winner / "last_ckpt.pt"
    ckpt_sha256: Optional[str] = None
    if not skip_hash_check:
        ckpt_sha256 = verify_checkpoint_sha256(ckpt_path, winner, checkpoints_csv)

    expected_data_sha = None if skip_hash_check else DATASET_SHA256
    val_images, val_labels = load_val_split(data_path, expected_sha256=expected_data_sha)

    model = load_winner_autoencoder(
        ckpt_path=ckpt_path,
        latent_dim=cfg["latent_dim"],
        channels=tuple(cfg["channels"]),
        device=dev,
    )
    val_res = extract_val_latents(model, val_images, device=dev)
    z_val = val_res["z"]

    logged_mse = run_log.get("final_val_mse")
    if logged_mse is not None and abs(val_res["val_mse"] - float(logged_mse)) > 1e-5:
        print(
            f"[WARN] Recomputed VAL MSE ({val_res['val_mse']:.6f}) differs from "
            f"logged ({logged_mse:.6f})"
        )

    stats = compute_latent_stats(z_val)
    pca_2d, pca_var_ratio = compute_pca_2d(z_val)
    tsne_2d = compute_tsne_2d(z_val, perplexity=30.0, seed=seed)
    umap_2d = compute_umap_2d(z_val, n_neighbors=15, min_dist=0.1, seed=seed)

    overlap = analyze_class_overlap(z_val, val_labels, class_names, k=10, top_pairs=3, examples_per_pair=3)

    if base_class is not None:
        base_idx = int(overlap["class_medoids"][int(base_class)])
    else:
        base_idx = int(overlap["global_medoid_idx"])
    base_label = int(val_labels[base_idx])

    top_dims = stats["var_order"][:n_traversal_dims]
    alphas = np.linspace(-3.0, 3.0, int(traversal_steps), dtype=np.float32)
    traversals = compute_latent_traversals(
        model=model,
        z_base=z_val[base_idx],
        dim_indices=top_dims,
        z_mean=stats["mean"],
        z_std=stats["std"],
        alphas=alphas,
        mode=traversal_mode,
        device=dev,
    )
    pop_sensitivity = compute_traversal_population_sensitivity(
        model=model,
        z_val=z_val,
        dim_indices=top_dims,
        z_std=stats["std"],
        n_probe=64,
        sigma_span=3.0,
        seed=seed,
        device=dev,
    )
    interpolations = compute_interpolations(
        model=model,
        z_val=z_val,
        val_images_uint8=val_images,
        val_labels=val_labels,
        class_names=class_names,
        overlap_summary=overlap,
        n_steps=interp_steps,
        device=dev,
    )

    figs_dir = Path(results_dir) / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    plot_latent_map(
        tsne_2d=tsne_2d,
        umap_2d=umap_2d,
        pca_2d=pca_2d,
        pca_var_ratio=pca_var_ratio,
        labels=val_labels,
        class_names=class_names,
        overlap_summary=overlap,
        winner=winner,
        latent_dim=int(cfg["latent_dim"]),
        out_path=figs_dir / "fig4a_latent_map.png",
    )
    plot_overlap_examples(
        val_images_uint8=val_images,
        overlap_summary=overlap,
        class_names=class_names,
        out_path=figs_dir / "fig4b_overlapping_classes.png",
    )
    plot_latent_traversals(
        traversals=traversals,
        base_orig_uint8=val_images[base_idx],
        base_class_name=class_names[base_label],
        base_idx=base_idx,
        out_path=figs_dir / "fig4c_latent_traversals.png",
    )
    plot_latent_interpolations(
        interpolations=interpolations,
        out_path=figs_dir / "fig4d_latent_interpolations.png",
    )
    plot_fig4_composite(
        tsne_2d=tsne_2d,
        umap_2d=umap_2d,
        pca_2d=pca_2d,
        pca_var_ratio=pca_var_ratio,
        labels=val_labels,
        class_names=class_names,
        overlap_summary=overlap,
        val_images_uint8=val_images,
        traversals=traversals,
        base_orig_uint8=val_images[base_idx],
        base_class_name=class_names[base_label],
        interpolations=interpolations,
        winner=winner,
        latent_dim=int(cfg["latent_dim"]),
        out_path=figs_dir / "fig4_latent_analysis.png",
    )

    summary = _build_json_summary(
        winner=winner,
        run_log=run_log,
        ckpt_path=ckpt_path,
        ckpt_sha256=ckpt_sha256,
        val_res=val_res,
        stats=stats,
        pca_var_ratio=pca_var_ratio,
        umap_available=umap_2d is not None,
        overlap=overlap,
        base_idx=base_idx,
        base_label=base_label,
        class_names=class_names,
        traversals=traversals,
        pop_sensitivity=pop_sensitivity,
        interpolations=interpolations,
    )

    out_json = Path(results_dir) / "step3_latent_analysis.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Step 3] Winner={winner} (d={cfg['latent_dim']}) | "
        f"VAL MSE={val_res['val_mse']:.6f} | PSNR={val_res['val_psnr_db']:.2f} dB"
    )
    print(
        f"[Step 3] 128-D k-NN purity={overlap['overall_knn_purity']:.3f}, "
        f"1-NN purity={overlap['overall_1nn_purity']:.3f}, "
        f"Silhouette={overlap['silhouette_overall']:.4f}"
    )
    top_pair = overlap["overlapping_pairs"][0]
    print(
        f"[Step 3] Top overlapping pair: {top_pair['name_a']} <-> {top_pair['name_b']} "
        f"(sym k-NN={top_pair['sym_knn_rate']:.3f}, centroid_dist={top_pair['centroid_dist']:.2f})"
    )
    print(f"[Step 3] Saved JSON summary -> {out_json}")
    print(f"[Step 3] Saved Fig. 4 panels -> {figs_dir}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="Path to dataset_64x64.npz")
    p.add_argument("--ckpt-dir", required=True, help="Root checkpoints directory (e.g., checkpoints)")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--selection", default="results/ae_selection.json")
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--checkpoints-csv", default="results/checkpoints.csv")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--n-traversal-dims", type=int, default=6)
    p.add_argument("--traversal-steps", type=int, default=9)
    p.add_argument("--traversal-mode", choices=["std_offset", "std_mean", "raw"], default="std_offset")
    p.add_argument("--interp-steps", type=int, default=9)
    p.add_argument("--base-class", type=int, default=None, help="Optional class ID (0..9) medoid for traversals")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--skip-hash-check", action="store_true")
    args = p.parse_args()

    run_step3_analysis(
        data_path=args.data,
        ckpt_dir=args.ckpt_dir,
        config_path=args.config,
        selection_path=args.selection,
        runs_dir=args.runs_dir,
        checkpoints_csv=args.checkpoints_csv,
        results_dir=args.results_dir,
        n_traversal_dims=args.n_traversal_dims,
        traversal_steps=args.traversal_steps,
        traversal_mode=args.traversal_mode,
        interp_steps=args.interp_steps,
        base_class=args.base_class,
        seed=args.seed,
        device=args.device,
        skip_hash_check=args.skip_hash_check,
    )


if __name__ == "__main__":
    main()
