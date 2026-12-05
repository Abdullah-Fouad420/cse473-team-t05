"""Step 3 (VAE Track): Latent space analysis & paired AE vs. VAE geometry metrics.

Strictly uses VAL split only (1,280 images, zero TEST access).
Reuses Team T05's Step 3 AE metrics from src/analysis/latent_space.py for exact parity.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy import stats as scipy_stats

from src.analysis.confusion_matrix import DEFAULT_T05_CLASSES as CLASS_NAMES
from src.analysis.latent_space import (
    _edge_energy as compute_sobel_sharpness,
    analyze_class_overlap,
    compute_latent_stats,
    compute_tsne_2d,
    compute_umap_2d,
    extract_val_latents,
    load_val_split,
    load_winner_autoencoder,
)
from src.models.vae import ConvVAE


def load_winner_vae(
    selection_path: str | Path = "results/vae/vae_selection.json",
    device: str = "cpu",
) -> Tuple[ConvVAE, dict]:
    with open(selection_path, "r", encoding="utf-8") as f:
        sel = json.load(f)
    ckpt_path = Path(sel["checkpoint_path"])
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = state.get("config", {})
    latent_dim = int(cfg.get("latent_dim", sel["latent_dim"]))
    channels = tuple(int(c) for c in cfg.get("channels", (32, 64, 128)))
    model = ConvVAE(latent_dim=latent_dim, channels=channels).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, sel


@torch.no_grad()
def extract_vae_val_latents(
    model: ConvVAE,
    val_images_uint8: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Extract deterministic mu, logvar, and reconstruction MSE on VAL."""
    model.eval()
    n = len(val_images_uint8)
    mu_list, lv_list = [], []
    se_det = 0.0
    se_stoch = 0.0
    kl_per_dim_sum = np.zeros(model.latent_dim, dtype=np.float64)
    gen = torch.Generator(device=device).manual_seed(1234)

    for i in range(0, n, batch_size):
        x_np = np.ascontiguousarray(val_images_uint8[i : i + batch_size].transpose(0, 3, 1, 2))
        x = torch.from_numpy(x_np).to(device).float().div_(255.0)
        mu, logvar = model.encode_params(x)
        recon_det = model.decode(mu)
        z_stoch = model.reparameterize(mu, logvar, generator=gen)
        recon_stoch = model.decode(z_stoch)

        se_det += torch.nn.functional.mse_loss(recon_det, x, reduction="sum").item()
        se_stoch += torch.nn.functional.mse_loss(recon_stoch, x, reduction="sum").item()
        kl_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim_sum += kl_dim.sum(dim=0).cpu().numpy()
        mu_list.append(mu.cpu().numpy())
        lv_list.append(logvar.cpu().numpy())

    z_mu = np.concatenate(mu_list, axis=0)
    z_logvar = np.concatenate(lv_list, axis=0)
    num_vals = n * 3 * 64 * 64
    val_mse_det = se_det / num_vals
    val_mse_stoch = se_stoch / num_vals
    kl_per_dim = kl_per_dim_sum / n
    return {
        "z_mu": z_mu,
        "z_logvar": z_logvar,
        "val_mse_det": float(val_mse_det),
        "val_mse_stoch": float(val_mse_stoch),
        "val_psnr_db": float(10.0 * math.log10(1.0 / max(val_mse_det, 1e-12))),
        "val_kl": float(kl_per_dim.sum()),
        "kl_per_dim": kl_per_dim,
    }


def compute_gaussianity_and_corr(z: np.ndarray, name: str) -> Dict[str, Any]:
    """Compute marginal Gaussianity, L2 norm shell, and ||Corr(Z) - I||_F."""
    norms = np.linalg.norm(z, axis=1)
    z_std_all = (z - z.mean(axis=0, keepdims=True)) / (z.std(axis=0, keepdims=True) + 1e-8)
    flat_std = z_std_all.ravel()
    # Subsample 20,000 values deterministically for KS test against N(0, 1)
    rng = np.random.default_rng(42)
    sub = rng.choice(flat_std, size=min(20_000, len(flat_std)), replace=False)
    ks_stat, ks_p = scipy_stats.kstest(sub, "norm")

    corr = np.corrcoef(z, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    off_diag = corr - np.eye(corr.shape[0])
    corr_frob = float(np.linalg.norm(off_diag, ord="fro"))
    mean_abs_off_corr = float(np.abs(off_diag).sum() / max(1, corr.shape[0] * (corr.shape[0] - 1)))

    dim_vars = z.var(axis=0)
    active_units = int((dim_vars > 0.01).sum())

    return {
        "name": name,
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "norm_cv": float(norms.std() / max(norms.mean(), 1e-8)),
        "expected_chi_norm": float(math.sqrt(z.shape[1])),
        "active_units_var_gt_001": active_units,
        "dim_std_min": float(z.std(axis=0).min()),
        "dim_std_median": float(np.median(z.std(axis=0))),
        "dim_std_max": float(z.std(axis=0).max()),
        "skewness_standardized": float(scipy_stats.skew(flat_std)),
        "excess_kurtosis_standardized": float(scipy_stats.kurtosis(flat_std)),
        "ks_stat_vs_normal": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "corr_frobenius_off_diag": corr_frob,
        "mean_abs_off_diag_corr": mean_abs_off_corr,
    }


@torch.no_grad()
def analyze_traversals(
    model: ConvVAE,
    z_mu: np.ndarray,
    kl_per_dim: np.ndarray,
    anchor_idx: int = 42,
    top_k: int = 6,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Sweep top-k highest-KL dimensions across [-3, +3] prior units + 64-image sensitivity."""
    model.eval()
    top_dims = np.argsort(-kl_per_dim)[:top_k].tolist()
    alphas = np.linspace(-3.0, 3.0, 9).tolist()

    z0 = torch.from_numpy(z_mu[anchor_idx : anchor_idx + 1]).float().to(device)
    rows = []
    for d_idx in top_dims:
        imgs = []
        for a in alphas:
            z_mod = z0.clone()
            z_mod[0, d_idx] = float(a)
            img = model.decode(z_mod)[0].cpu().numpy().transpose(1, 2, 0)
            imgs.append(np.clip(img, 0.0, 1.0))
        rows.append({"dim": int(d_idx), "kl": float(kl_per_dim[d_idx]), "std": float(z_mu[:, d_idx].std())})

    # 64-image population luminance / RGB sensitivity
    rng = np.random.default_rng(42)
    pop_idx = rng.choice(len(z_mu), size=min(64, len(z_mu)), replace=False)
    z_pop = torch.from_numpy(z_mu[pop_idx]).float().to(device)
    pop_sensitivity = []
    for d_idx in top_dims:
        z_low, z_high = z_pop.clone(), z_pop.clone()
        z_low[:, d_idx] = -2.5
        z_high[:, d_idx] = 2.5
        im_low = model.decode(z_low).cpu().numpy()
        im_high = model.decode(z_high).cpu().numpy()
        diff = im_high - im_low
        lum_low = 0.299 * im_low[:, 0] + 0.587 * im_low[:, 1] + 0.114 * im_low[:, 2]
        lum_high = 0.299 * im_high[:, 0] + 0.587 * im_high[:, 1] + 0.114 * im_high[:, 2]
        pop_sensitivity.append(
            {
                "dim": int(d_idx),
                "kl": float(kl_per_dim[d_idx]),
                "mean_abs_pixel_change": float(np.abs(diff).mean()),
                "delta_luminance": float((lum_high - lum_low).mean()),
                "delta_r": float(diff[:, 0].mean()),
                "delta_g": float(diff[:, 1].mean()),
                "delta_b": float(diff[:, 2].mean()),
            }
        )

    return {
        "anchor_idx": int(anchor_idx),
        "top_dims": top_dims,
        "alphas": alphas,
        "dim_info": rows,
        "population_sensitivity_64": pop_sensitivity,
    }


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    na = np.linalg.norm(a) + 1e-8
    nb = np.linalg.norm(b) + 1e-8
    ua, ub = a / na, b / nb
    dot = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    omega = math.acos(dot)
    if omega < 1e-4:
        return (1.0 - t) * a + t * b
    so = math.sin(omega)
    dir_vec = (math.sin((1.0 - t) * omega) / so) * ua + (math.sin(t * omega) / so) * ub
    target_norm = (1.0 - t) * na + t * nb
    return target_norm * dir_vec


@torch.no_grad()
def analyze_interpolations_paired(
    ae_model,
    vae_model: ConvVAE,
    z_ae: np.ndarray,
    z_vae: np.ndarray,
    val_labels: np.ndarray,
    pairs: List[Tuple[int, int]],
    device: str = "cpu",
    n_steps: int = 9,
) -> List[Dict[str, Any]]:
    """Compare AE vs. VAE LERP and SLERP on identical VAL image index pairs."""
    ts = np.linspace(0.0, 1.0, n_steps)
    results = []
    for idx_a, idx_b in pairs:
        cls_a = CLASS_NAMES[int(val_labels[idx_a])]
        cls_b = CLASS_NAMES[int(val_labels[idx_b])]
        entry: Dict[str, Any] = {
            "idx_a": int(idx_a),
            "idx_b": int(idx_b),
            "class_a": cls_a,
            "class_b": cls_b,
        }
        for tag, model, z_mat in [("ae", ae_model, z_ae), ("vae", vae_model, z_vae)]:
            za, zb = z_mat[idx_a], z_mat[idx_b]
            end_norm = 0.5 * (np.linalg.norm(za) + np.linalg.norm(zb))
            lerp_z = np.stack([(1.0 - t) * za + t * zb for t in ts], axis=0)
            slerp_z = np.stack([_slerp(za, zb, float(t)) for t in ts], axis=0)

            lerp_imgs = model.decode(torch.from_numpy(lerp_z).float().to(device)).cpu().numpy()
            slerp_imgs = model.decode(torch.from_numpy(slerp_z).float().to(device)).cpu().numpy()

            lerp_edges = [compute_sobel_sharpness(im.transpose(1, 2, 0)) for im in lerp_imgs]
            slerp_edges = [compute_sobel_sharpness(im.transpose(1, 2, 0)) for im in slerp_imgs]
            end_edge = 0.5 * (lerp_edges[0] + lerp_edges[-1])

            mid = n_steps // 2
            mid_norm_ratio = float(np.linalg.norm(lerp_z[mid]) / max(end_norm, 1e-8))
            lerp_edge_ratio = float(lerp_edges[mid] / max(end_edge, 1e-8))
            slerp_edge_ratio = float(slerp_edges[mid] / max(end_edge, 1e-8))

            # Step-to-step pixel L2 smoothness
            step_diffs = [
                float(np.sqrt(np.mean((lerp_imgs[k + 1] - lerp_imgs[k]) ** 2)))
                for k in range(n_steps - 1)
            ]
            entry[tag] = {
                "latent_distance": float(np.linalg.norm(zb - za)),
                "midpoint_norm_ratio": round(mid_norm_ratio, 4),
                "midpoint_edge_ratio_lerp": round(lerp_edge_ratio, 4),
                "midpoint_edge_ratio_slerp": round(slerp_edge_ratio, 4),
                "mean_step_pixel_l2": round(float(np.mean(step_diffs)), 5),
                "max_step_pixel_l2": round(float(np.max(step_diffs)), 5),
            }
        results.append(entry)
    return results


@torch.no_grad()
def analyze_prior_sampling(
    ae_model,
    vae_model: ConvVAE,
    z_ae: np.ndarray,
    z_vae: np.ndarray,
    n_samples: int = 16,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Compare prior generation z ~ N(0, I) across VAE, AE N(0,I), and AE empirical Gaussian."""
    rng = np.random.default_rng(42)
    z_std = rng.standard_normal((n_samples, z_vae.shape[1])).astype(np.float32)

    # AE empirical Gaussian N(mu_AE, Cov_AE)
    mu_ae = z_ae.mean(axis=0)
    cov_ae = np.cov(z_ae, rowvar=False) + 1e-4 * np.eye(z_ae.shape[1])
    z_ae_emp = rng.multivariate_normal(mu_ae, cov_ae, size=n_samples).astype(np.float32)

    vae_imgs = vae_model.decode(torch.from_numpy(z_std).to(device)).cpu().numpy()
    ae_std_imgs = ae_model.decode(torch.from_numpy(z_std).to(device)).cpu().numpy()
    ae_emp_imgs = ae_model.decode(torch.from_numpy(z_ae_emp).to(device)).cpu().numpy()

    def _img_stats(imgs: np.ndarray, z_samples: np.ndarray, z_ref: np.ndarray) -> Dict[str, float]:
        sobel_vals = [compute_sobel_sharpness(im.transpose(1, 2, 0)) for im in imgs]
        color_stds = [float(im.std()) for im in imgs]
        # Nearest VAL latent L2 distance
        dists = np.linalg.norm(z_samples[:, None, :] - z_ref[None, :, :], axis=2).min(axis=1)
        return {
            "mean_sobel_sharpness": round(float(np.mean(sobel_vals)), 5),
            "mean_pixel_std": round(float(np.mean(color_stds)), 5),
            "mean_nearest_val_latent_dist": round(float(dists.mean()), 3),
        }

    return {
        "n_samples": n_samples,
        "vae_prior_N0I": _img_stats(vae_imgs, z_std, z_vae),
        "ae_prior_N0I": _img_stats(ae_std_imgs, z_std, z_ae),
        "ae_empirical_gaussian": _img_stats(ae_emp_imgs, z_ae_emp, z_ae),
    }


def run_vae_step3_analysis(
    data_path: str | Path = "data/dataset_64x64.npz",
    vae_sel_path: str | Path = "results/vae/vae_selection.json",
    ae_ckpt_path: str | Path = "checkpoints/run3_latent128/last_ckpt.pt",
    out_dir: str | Path = "results/vae",
) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_images, val_labels = load_val_split(data_path)

    vae_model, vae_sel = load_winner_vae(vae_sel_path, device=device)
    ae_model = load_winner_autoencoder(ae_ckpt_path, latent_dim=128, device=device)

    vae_ext = extract_vae_val_latents(vae_model, val_images, device=device)
    z_vae = vae_ext["z_mu"]
    ae_out = extract_val_latents(ae_model, val_images, device=device)
    z_ae, ae_mse = ae_out["z"], ae_out["val_mse"]

    geom_ae = compute_gaussianity_and_corr(z_ae, "AE (run3_latent128)")
    geom_vae = compute_gaussianity_and_corr(z_vae, f"VAE ({vae_sel['winner_run_id']})")

    pca_vae = compute_latent_stats(z_vae)
    overlap_vae = analyze_class_overlap(z_vae, val_labels, CLASS_NAMES)
    overlap_ae = analyze_class_overlap(z_ae, val_labels, CLASS_NAMES)
    umap_vae = compute_umap_2d(z_vae)
    tsne_vae = compute_tsne_2d(z_vae)
    umap_ae = compute_umap_2d(z_ae)
    tsne_ae = compute_tsne_2d(z_ae)

    kl_spectra: Dict[str, np.ndarray] = {"beta_4.0": vae_ext["kl_per_dim"]}
    for tag, ckpt_p in [
        ("beta_0.25", Path("checkpoints/vae/vae_run4_beta025/last_ckpt.pt")),
        ("beta_1.0", Path("checkpoints/vae/vae_run3_latent128/last_ckpt.pt")),
    ]:
        if ckpt_p.exists():
            st = torch.load(ckpt_p, map_location=device, weights_only=False)
            m_tmp = ConvVAE(latent_dim=128, channels=(32, 64, 128)).to(device)
            m_tmp.load_state_dict(st["model"])
            kl_spectra[tag] = extract_vae_val_latents(m_tmp, val_images, device=device)["kl_per_dim"]
        else:
            kl_spectra[tag] = np.zeros(128, dtype=np.float64)
    traversals_vae = analyze_traversals(
        vae_model, z_vae, vae_ext["kl_per_dim"], anchor_idx=42, top_k=6, device=device
    )

    # Exact same 4 cross-class VAL index pairs from AE Step 3
    ae_step3_path = Path("results/step3_latent_analysis.json")
    if ae_step3_path.exists():
        with open(ae_step3_path, "r", encoding="utf-8") as f:
            ae_s3 = json.load(f)
        pairs = [(p["val_idx_a"], p["val_idx_b"]) for p in ae_s3["interpolations"]]
    else:
        pairs = [(42, 176), (176, 703), (1200, 42), (437, 1200)]

    interp_paired = analyze_interpolations_paired(
        ae_model, vae_model, z_ae, z_vae, val_labels, pairs, device=device
    )
    prior_stats = analyze_prior_sampling(ae_model, vae_model, z_ae, z_vae, device=device)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary = {
        "winner_vae": vae_sel,
        "val_recon": {
            "ae_val_mse": round(float(ae_mse), 6),
            "ae_val_psnr_db": round(float(10.0 * math.log10(1.0 / max(ae_mse, 1e-12))), 3),
            "vae_val_mse_det": round(vae_ext["val_mse_det"], 6),
            "vae_val_mse_stoch": round(vae_ext["val_mse_stoch"], 6),
            "vae_val_psnr_db": round(vae_ext["val_psnr_db"], 3),
            "vae_val_kl": round(vae_ext["val_kl"], 4),
        },
        "geometry_comparison": {"ae": geom_ae, "vae": geom_vae},
        "pca_vae": {
            "effective_dim": round(float(pca_vae["effective_dim_pr"]), 2),
            "pc1_pc2_var_pct": round(float(100.0 * pca_vae["pca_cumvar"].get("2", 0.0)), 2),
            "pc1_64_var_pct": round(float(100.0 * pca_vae["pca_cumvar"].get("64", 0.0)), 2),
        },
        "overlap_vae": {
            "overall_1nn_purity": round(float(overlap_vae["overall_1nn_purity"]), 4),
            "overall_10nn_purity": round(float(overlap_vae["overall_knn_purity"]), 4),
            "silhouette_score": round(float(overlap_vae["silhouette_overall"]), 4),
            "per_class_silhouette": {v["class_name"]: round(float(v["silhouette"]), 4) for v in overlap_vae["per_class"]},
            "top_overlapping_pairs": overlap_vae["overlapping_pairs"][:5],
        },
        "traversals_vae": traversals_vae,
        "interpolations_paired": interp_paired,
        "prior_sampling": prior_stats,
    }

    with open(out_path / "step3_vae_latent_analysis.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save numpy arrays for fast plotting in vae_ae_compare.py
    np.savez_compressed(
        out_path / "step3_vae_arrays.npz",
        z_ae=z_ae.astype(np.float32),
        z_vae=z_vae.astype(np.float32),
        z_vae_logvar=vae_ext["z_logvar"].astype(np.float32),
        kl_per_dim=vae_ext["kl_per_dim"].astype(np.float32),
        umap_vae=umap_vae.astype(np.float32),
        tsne_vae=tsne_vae.astype(np.float32),
        umap_ae=umap_ae.astype(np.float32),
        tsne_ae=tsne_ae.astype(np.float32),
        knn10_cm_vae=np.asarray(overlap_vae["knn_rates"], dtype=np.float32),
        knn10_cm_ae=np.asarray(overlap_ae["knn_rates"], dtype=np.float32),
        kl_beta025=kl_spectra["beta_0.25"].astype(np.float32),
        kl_beta1=kl_spectra["beta_1.0"].astype(np.float32),
        kl_beta4=kl_spectra["beta_4.0"].astype(np.float32),
        val_labels=val_labels.astype(np.int64),
    )
    print(f"Saved VAE Step 3 analysis to {out_path / 'step3_vae_latent_analysis.json'}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/dataset_64x64.npz")
    p.add_argument("--vae-sel", default="results/vae/vae_selection.json")
    p.add_argument("--ae-ckpt", default="checkpoints/run3_latent128/last_ckpt.pt")
    p.add_argument("--out-dir", default="results/vae")
    args = p.parse_args()
    run_vae_step3_analysis(args.data, args.vae_sel, args.ae_ckpt, args.out_dir)


if __name__ == "__main__":
    main()
