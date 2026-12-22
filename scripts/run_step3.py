"""Milestone 2 Step 3 -- end-to-end: new images from the frozen M1 ConvVAE (beta=4, d=128).

Run (Colab, from repo root, after copying the 3 files of src/generation + this script):
  python -m scripts.run_step3 --data data/dataset_64x64.npz \
      --vae-ckpt /content/drive/MyDrive/cse473/checkpoints/vae/vae_run5_beta4/last_ckpt.pt \
      --classifier-ckpt checkpoints/<best_classifier>/best_ckpt.pt --device cuda

Never loads TEST. Gaussians are fitted on TRAIN mu only (leakage-guarded).
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np

from src.generation.latent_gaussian import (
    DecodeHelper, encode_train_mu, fit_class_gaussians, fit_gaussian, load_frozen_vae,
    sample_class_conditional, sample_standard_normal,
)
from src.generation.eval_gen import (
    FID_BIAS_NOTE, classifier_agreement, compute_fid, make_torch_predict_fn, nearest_train,
    plot_copy_check, to_uint8, val_recon_error,
)

VAE_SHA = "0bdbc2bddeed38c393acd05a369d880236d9c48e05c8775bed8fd0af4d22dce1"  # vae_run5_beta4
CLASSES = ["box turtle", "peacock", "Leonberg", "Newfoundland", "howler monkey",
           "fire engine", "milk can", "snowplow", "toilet seat", "geyser"]


def grid(imgs01: np.ndarray, rows=8, cols=8) -> np.ndarray:
    n, h, w, c = imgs01.shape
    g = np.ones((rows * h, cols * w, c), np.float32)
    for k in range(min(n, rows * cols)):
        r, q = divmod(k, cols)
        g[r * h:(r + 1) * h, q * w:(q + 1) * w] = imgs01[k]
    return np.clip(g, 0, 1)


def load_classifier(path, device):
    import torch
    from src.eval_checkpoint import build_model_from_checkpoint
    ck = torch.load(path, map_location=device, weights_only=False)
    model, mtype = build_model_from_checkpoint(ck)
    return model.to(device).eval(), (mtype == "m2_classifier")   # M2 classifiers use z-score inputs


def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset_64x64.npz")
    ap.add_argument("--vae-ckpt", required=True)
    ap.add_argument("--vae-sha", default=VAE_SHA, help="expected SHA-256 of the VAE ckpt, or 'skip' (retrained VAE)")
    ap.add_argument("--classifier-ckpt", default=None, help="Best Classifier (Abdullah, Step 2)")
    ap.add_argument("--norm-stats", default="configs/norm_stats.json")
    ap.add_argument("--n-fid", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True); (out / "tables").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    d = np.load(a.data, allow_pickle=False)          # TEST keys never read
    x_tr, y_tr = d["train_images"], d["train_labels"].astype(np.int64)
    x_va = d["val_images"]
    train_idx = np.arange(len(x_tr))
    assert len(x_tr) == 11517 and len(x_va) == 1280

    vae, dim = load_frozen_vae(a.vae_ckpt, None if a.vae_sha == "skip" else a.vae_sha, a.device)
    dec = DecodeHelper(vae, a.device)

    mu = encode_train_mu(vae, x_tr, device=a.device)
    assert mu.shape == (11517, dim)
    n_dead = int((mu.var(0) < 0.01).sum())

    # --- unconditional (Fig. 3) ---
    g_all = fit_gaussian(mu, "full", indices=train_idx, allowed_indices=train_idx)
    z_fit = g_all.sample(64, seed=a.seed); z_std = sample_standard_normal(64, dim, seed=a.seed)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.8))
    ax[0].imshow(grid(dec(z_std))); ax[0].set_title("64 decoded N(0, I) samples", pad=10)
    ax[1].imshow(grid(dec(z_fit))); ax[1].set_title("64 decoded fitted-Gaussian samples (TRAIN mu, full cov)", pad=10)
    for x in ax: x.axis("off")
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(out / "figures/fig3_unconditional_samples.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # --- class-conditional: Ledoit-Wolf per class (TRAIN only) ---
    gs = fit_class_gaussians(mu, y_tr, "ledoit_wolf", indices=train_idx, allowed_indices=train_idx)
    per = a.n_fid // 10
    z_cc, y_cc = sample_class_conditional(gs, per, seed=a.seed)
    x_cc = dec(z_cc)
    np.savez_compressed(out / "step3_class_samples_vae.npz", z=z_cc, y=y_cc)

    # --- FID (5,000 gen vs TRAIN) ---
    fid_cc = compute_fid(to_uint8(x_cc), x_tr, a.device)
    fid_uncond = compute_fid(to_uint8(dec(g_all.sample(a.n_fid, seed=a.seed + 1))), x_tr, a.device)
    fid_std = compute_fid(to_uint8(dec(sample_standard_normal(a.n_fid, dim, seed=a.seed + 2))), x_tr, a.device)

    # --- classifier agreement ---
    agree = None
    if a.classifier_ckpt:
        import torch
        clf, zscore = load_classifier(a.classifier_ckpt, a.device)
        pre = None
        if zscore:
            st = json.load(open(a.norm_stats))
            m = torch.tensor(st["mean"]).view(1, 3, 1, 1).to(a.device); s = torch.tensor(st["std"]).view(1, 3, 1, 1).to(a.device)
            pre = lambda x: (x - m) / s
        agree = classifier_agreement(make_torch_predict_fn(clf, a.device, pre), x_cc, y_cc)

    # --- copy check (Fig. 6): 1 sample/class vs nearest TRAIN image (10 pairs) ---
    sel = np.concatenate([np.where(y_cc == c)[0][:1] for c in range(10)])
    idx, dist = nearest_train(x_cc[sel], x_tr)
    plot_copy_check(x_cc[sel], x_tr, idx, dist, out / "figures/fig6_copy_check_vae.png",
                    labels=[CLASSES[y_cc[i]] for i in sel], n_show=10)
    d_all = nearest_train(x_cc[::10][:500], x_tr)[1]

    rec = val_recon_error(vae, x_va, a.device)
    row = {
        "model": "M1 ConvVAE (vae_run5_beta4, beta=4.0, d=128)", "fid_5000_classcond": round(fid_cc, 2),
        "fid_5000_unconditional": round(fid_uncond, 2), "fid_5000_N01_baseline": round(fid_std, 2),
        "classifier_agreement_pct": None if agree is None else round(agree["agreement_pct"], 2),
        "agreement_per_class": None if agree is None else {CLASSES[c]: round(v, 1) for c, v in agree["per_class_pct"].items()},
        "val_mse_0_1": round(rec["val_mse"], 6), "val_mae_0_1": round(rec["val_mae"], 6),
        "val_psnr_db": round(rec["val_psnr_db"], 2),
        "copy_check_rms_dist_median": round(float(np.median(d_all)), 4),
        "copy_check_rms_dist_min": round(float(d_all.min()), 4),
        "dead_latent_dims_in_train_mu": n_dead, "cov_unconditional": "full (+1e-6 jitter)",
        "cov_per_class": "Ledoit-Wolf", "fid_library": "torchmetrics FrechetInceptionDistance(2048)",
        "fid_bias_note": FID_BIAS_NOTE, "seed": a.seed, "vae_sha256": a.vae_sha,
        "wall_time_sec": round(time.time() - t0, 1),
    }
    (out / "runs/step3_generation_vae_beta4.json").write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "tables/table_2_3_vae_row.md").write_text(
        "| Model | FID-5000 (class-cond) | FID-5000 (uncond) | Classifier agreement % | VAL MSE [0,1] | PSNR dB |\n|---|---|---|---|---|---|\n"
        f"| {row['model']} | {row['fid_5000_classcond']} | {row['fid_5000_unconditional']} | "
        f"{row['classifier_agreement_pct']} | {row['val_mse_0_1']} | {row['val_psnr_db']} |\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in row.items() if k != "fid_bias_note"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
