"""Step 3 covariance ablation: diag vs Ledoit-Wolf vs full for per-class Gaussians (TRAIN mu only).

Reports (a) overall FID-5000 per cov type over N seeds, (b) per-class FID (500 gen vs that class's TRAIN,
HIGHLY BIASED at this N -> only compare cov types against each other), (c) Ledoit-Wolf shrinkage and
condition numbers per class (the justification evidence).

  python -m scripts.cov_ablation --data <npz> --vae-ckpt <last_ckpt.pt> --device cuda
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np

from src.generation.latent_gaussian import (
    DecodeHelper, encode_train_mu, fit_class_gaussians, load_frozen_vae, sample_class_conditional,
)
from src.generation.eval_gen import compute_fid, to_uint8

CLASSES = ["box turtle", "peacock", "Leonberg", "Newfoundland", "howler monkey",
           "fire engine", "milk can", "snowplow", "toilet seat", "geyser"]
TYPES = ["diag", "ledoit_wolf", "full"]


def main():
    from sklearn.covariance import LedoitWolf
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vae-ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--n-gen", type=int, default=5000)
    ap.add_argument("--no-per-class", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out); (out / "runs").mkdir(parents=True, exist_ok=True); (out / "tables").mkdir(parents=True, exist_ok=True)

    d = np.load(a.data, allow_pickle=False)
    x_tr, y_tr = d["train_images"], d["train_labels"].astype(np.int64)   # TEST never read
    idx = np.arange(len(x_tr))
    vae, dim = load_frozen_vae(a.vae_ckpt, None, a.device)
    dec = DecodeHelper(vae, a.device)
    mu = encode_train_mu(vae, x_tr, device=a.device)

    # (c) shrinkage + conditioning evidence
    evid = {}
    for c in range(10):
        m = mu[y_tr == c].astype(np.float64)
        lw = LedoitWolf().fit(m)
        full = np.cov(m, rowvar=False)
        ev_full = np.linalg.eigvalsh(full); ev_lw = np.linalg.eigvalsh(lw.covariance_)
        evid[CLASSES[c]] = {"n": int(len(m)), "n_over_d": round(len(m) / dim, 2),
                            "lw_shrinkage": round(float(lw.shrinkage_), 4),
                            "cond_full": float(ev_full[-1] / max(ev_full[0], 1e-12)),
                            "cond_lw": float(ev_lw[-1] / ev_lw[0])}

    # (a) overall FID per cov type per seed
    overall = {t: [] for t in TYPES}
    samples_cache = {}
    for t in TYPES:
        gs = fit_class_gaussians(mu, y_tr, t, indices=idx, allowed_indices=idx)
        for s in a.seeds:
            z, y = sample_class_conditional(gs, a.n_gen // 10, seed=s)
            x = dec(z)
            overall[t].append(round(compute_fid(to_uint8(x), x_tr, a.device), 2))
            if s == a.seeds[0]:
                samples_cache[t] = (x, y)

    # (b) per-class FID (first seed only)
    per_class = {}
    if not a.no_per_class:
        for t in TYPES:
            x, y = samples_cache[t]
            per_class[t] = {CLASSES[c]: round(compute_fid(to_uint8(x[y == c]), x_tr[y_tr == c], a.device), 1)
                            for c in range(10)}

    res = {"seeds": a.seeds, "overall_fid_5000": overall,
           "overall_mean": {t: round(float(np.mean(v)), 2) for t, v in overall.items()},
           "overall_seed_range": {t: round(float(np.ptp(v)), 2) for t, v in overall.items()},
           "per_class_fid_BIASED_relative_only": per_class, "cov_evidence_per_class": evid,
           "wall_time_sec": round(time.time() - t0, 1)}
    (out / "runs/step3_cov_ablation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    lines = ["| cov type | FID-5000 per seed | mean | seed range |", "|---|---|---|---|"]
    for t in TYPES:
        lines.append(f"| {t} | {overall[t]} | {res['overall_mean'][t]} | {res['overall_seed_range'][t]} |")
    (out / "tables/step3_cov_ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_class_fid_BIASED_relative_only"}, indent=2))
    if per_class:
        print("\nper-class FID (biased, relative only):")
        for c in CLASSES:
            print(f"{c:14s}", {t: per_class[t][c] for t in TYPES})


if __name__ == "__main__":
    main()
