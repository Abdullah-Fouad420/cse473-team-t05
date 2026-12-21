"""Reusable generation evaluation (Milestone 2, Step 3) -- shared with Step 4 VAE-GAN.

Images convention: uint8 (N,64,64,3) for FID/copy-check inputs, float32 [0,1] (N,64,64,3) from decoders.

FID library: torchmetrics.image.fid.FrechetInceptionDistance (feature=2048, Inception-v3 pool3,
ImageNet weights via torch-fidelity). Install: pip install torchmetrics torch-fidelity.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np

FID_BIAS_NOTE = (
    "FID is a biased estimator: with few samples the covariance of 2048-D Inception features is "
    "poorly estimated (rank <= N-1) so FID is inflated and its value depends on N. Numbers are only "
    "comparable at equal N (here 5,000 generated vs. 11,517 TRAIN reals) and with the same "
    "Inception weights; Inception is ImageNet-trained but images are 64x64 upsampled to 299x299, "
    "so absolute values are not comparable to published FIDs."
)


def to_uint8(imgs01: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(imgs01) * 255.0), 0, 255).astype(np.uint8)


def compute_fid(gen_uint8: np.ndarray, real_uint8: np.ndarray, device: str = "cpu",
                batch_size: int = 250) -> float:
    """FID(gen, real) with torchmetrics. Inputs uint8 (N,64,64,3)."""
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    def feed(arr, real):
        for i in range(0, len(arr), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(arr[i:i + batch_size])).permute(0, 3, 1, 2)
            fid.update(b.to(device), real=real)

    feed(real_uint8, True)
    feed(gen_uint8, False)
    return float(fid.compute().item())


def classifier_agreement(predict_fn: Callable[[np.ndarray], np.ndarray], gen01: np.ndarray,
                         requested: np.ndarray, n_classes: int = 10) -> Dict[str, object]:
    """% of class-conditional samples predicted as the requested class.

    predict_fn: float32 [0,1] (N,64,64,3) -> int predictions (N,). The caller applies whatever
    preprocessing the Best Classifier was trained with (inside predict_fn).
    """
    pred = np.asarray(predict_fn(gen01))
    requested = np.asarray(requested)
    hit = pred == requested
    per_class = {c: float(100 * hit[requested == c].mean()) for c in range(n_classes)
                 if (requested == c).any()}
    return {"agreement_pct": float(100 * hit.mean()), "per_class_pct": per_class, "n": int(len(hit))}


def make_torch_predict_fn(classifier, device: str = "cpu", preprocess: Optional[Callable] = None,
                          batch_size: int = 256):
    """Wrap a torch classifier (expects (B,3,64,64)); `preprocess` maps [0,1] tensors to its input."""
    import torch

    @torch.no_grad()
    def fn(x01: np.ndarray) -> np.ndarray:
        classifier.eval()
        out = []
        for i in range(0, len(x01), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(x01[i:i + batch_size])).permute(0, 3, 1, 2).float().to(device)
            if preprocess is not None:
                b = preprocess(b)
            out.append(classifier(b).argmax(1).cpu().numpy())
        return np.concatenate(out)
    return fn


def nearest_train(gen01: np.ndarray, train_uint8: np.ndarray, chunk: int = 1024):
    """Nearest TRAIN image per generated sample by pixel L2 on [0,1] images.

    Returns (idx (n,), dist (n,)) where dist is RMS per-pixel distance (0 = exact copy).
    """
    g = np.asarray(gen01, dtype=np.float32).reshape(len(gen01), -1)
    best_d = np.full(len(g), np.inf, dtype=np.float64)
    best_i = np.zeros(len(g), dtype=np.int64)
    gn = (g ** 2).sum(1)
    for s in range(0, len(train_uint8), chunk):
        t = train_uint8[s:s + chunk].reshape(-1, g.shape[1]).astype(np.float32) / 255.0
        d2 = gn[:, None] + (t ** 2).sum(1)[None] - 2.0 * g @ t.T
        j = d2.argmin(1)
        dj = d2[np.arange(len(g)), j]
        upd = dj < best_d
        best_d[upd], best_i[upd] = dj[upd], j[upd] + s
    rms = np.sqrt(np.maximum(best_d, 0.0) / g.shape[1])
    return best_i, rms


def plot_copy_check(gen01, train_uint8, idx, dist, out_path, labels: Optional[Sequence[str]] = None,
                    n_show: int = 12) -> None:
    """Fig. 6: generated sample (top) over its nearest TRAIN image (bottom) with distance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n_show, len(gen01))
    fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 4.0))
    ax = np.atleast_2d(ax).reshape(2, n)
    for k in range(n):
        ax[0, k].imshow(np.clip(gen01[k], 0, 1)); ax[0, k].axis("off")
        ax[1, k].imshow(train_uint8[idx[k]]); ax[1, k].axis("off")
        ax[1, k].text(0.5, -0.06, f"d={dist[k]:.3f}", transform=ax[1, k].transAxes, ha="center", va="top", fontsize=7)
        if labels is not None:
            ax[0, k].set_title(str(labels[k]), fontsize=7)
    ax[0, 0].text(-0.1, 0.5, "generated", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    ax[1, 0].text(-0.1, 0.5, "nearest TRAIN", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle("Copy check: RMS pixel distance (0 = exact copy)", fontsize=9)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def val_recon_error(vae, val_uint8: np.ndarray, device: str = "cpu", batch_size: int = 256) -> Dict[str, float]:
    """Per-pixel VAL reconstruction error in [0,1] using deterministic mu decoding."""
    import torch
    se = ae = 0.0
    cnt = 0
    with torch.no_grad():
        for i in range(0, len(val_uint8), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(val_uint8[i:i + batch_size])).permute(0, 3, 1, 2)
            x = x.float().div(255.0).to(device)
            r = vae.decode(vae.encode(x, sample=False))
            se += float(((r - x) ** 2).sum()); ae += float((r - x).abs().sum()); cnt += x.numel()
    mse = se / cnt
    return {"val_mse": mse, "val_mae": ae / cnt, "val_psnr_db": float(10 * np.log10(1.0 / mse))}
