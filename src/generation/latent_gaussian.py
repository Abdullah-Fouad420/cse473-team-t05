"""Latent-Gaussian fitting and sampling for the frozen M1 ConvVAE (Milestone 2, Step 3).

Design rules enforced here
--------------------------
* Gaussians are fitted ONLY on TRAIN posterior means (mu). Every fit function accepts the
  dataset indices of the rows it receives plus the set of allowed indices (TRAIN, or the
  10% subset in Step 5) and raises if any row falls outside it.
* Sampling uses z = mu + L @ eps with L = chol(Sigma + jitter*I).
* Covariance types: "full", "diag", "ledoit_wolf".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np

COV_TYPES = ("full", "diag", "ledoit_wolf")


class LeakageError(ValueError):
    """Raised when a fit is attempted on rows outside the allowed index set."""


@dataclass
class LatentGaussian:
    mean: np.ndarray          # (d,)
    cov: np.ndarray           # (d, d)
    chol: np.ndarray          # (d, d) lower-triangular, chol @ chol.T = cov + jitter*I
    cov_type: str
    n_fit: int
    jitter: float

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    def sample(self, n: int, rng: Optional[np.random.Generator] = None,
               seed: Optional[int] = None) -> np.ndarray:
        """Return (n, d) float32 samples: z = mean + L @ eps, eps ~ N(0, I)."""
        if rng is None:
            rng = np.random.default_rng(seed)
        eps = rng.standard_normal((n, self.dim))
        return (self.mean + eps @ self.chol.T).astype(np.float32)


def sample_standard_normal(n: int, dim: int = 128, seed: Optional[int] = None) -> np.ndarray:
    """The N(0, I) baseline for Fig. 3."""
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def assert_allowed(indices: Iterable[int], allowed: Iterable[int], name: str = "fit") -> None:
    idx, ok = set(map(int, indices)), set(map(int, allowed))
    bad = idx - ok
    if bad:
        raise LeakageError(f"{name}: {len(bad)} row(s) outside the allowed split "
                           f"(e.g. {sorted(bad)[:5]}). Gaussians must use TRAIN mu only.")


def _cholesky_with_jitter(cov: np.ndarray, base_jitter: float, max_tries: int = 8):
    d = cov.shape[0]
    jitter = base_jitter
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d)), jitter
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("Cholesky failed even after jitter escalation.")


def _estimate_cov(mu: np.ndarray, cov_type: str) -> np.ndarray:
    if cov_type == "full":
        return np.cov(mu, rowvar=False)
    if cov_type == "diag":
        return np.diag(mu.var(axis=0, ddof=1))
    if cov_type == "ledoit_wolf":
        from sklearn.covariance import LedoitWolf
        return LedoitWolf().fit(mu).covariance_
    raise ValueError(f"cov_type must be one of {COV_TYPES}, got {cov_type!r}")


def fit_gaussian(mu: np.ndarray, cov_type: str = "full", jitter: float = 1e-6,
                 indices: Optional[np.ndarray] = None,
                 allowed_indices: Optional[np.ndarray] = None) -> LatentGaussian:
    """Fit one multivariate Gaussian to posterior means `mu` of shape (n, d)."""
    mu = np.asarray(mu, dtype=np.float64)
    if mu.ndim != 2 or mu.shape[0] < 2:
        raise ValueError("mu must be (n>=2, d)")
    if not np.isfinite(mu).all():
        raise ValueError("mu contains NaN/Inf")
    if (indices is None) != (allowed_indices is None):
        raise ValueError("Pass both `indices` and `allowed_indices`, or neither.")
    if indices is not None:
        assert_allowed(indices, allowed_indices)
    cov = _estimate_cov(mu, cov_type)
    chol, used = _cholesky_with_jitter(cov, jitter)
    return LatentGaussian(mu.mean(axis=0), cov, chol, cov_type, mu.shape[0], used)


def fit_class_gaussians(mu: np.ndarray, labels: np.ndarray, cov_type: str = "ledoit_wolf",
                        jitter: float = 1e-6, indices: Optional[np.ndarray] = None,
                        allowed_indices: Optional[np.ndarray] = None,
                        n_classes: int = 10) -> Dict[int, LatentGaussian]:
    """One Gaussian per class. Labels must come from the same allowed split as `mu`."""
    mu, labels = np.asarray(mu), np.asarray(labels)
    if len(mu) != len(labels):
        raise ValueError("mu and labels length mismatch")
    if indices is not None:
        if allowed_indices is None:
            raise ValueError("Pass both `indices` and `allowed_indices`, or neither.")
        assert_allowed(indices, allowed_indices, "fit_class_gaussians")
    out = {}
    for c in range(n_classes):
        m = mu[labels == c]
        if len(m) < 2:
            raise ValueError(f"class {c} has {len(m)} codes; need >= 2")
        out[c] = fit_gaussian(m, cov_type, jitter)
    return out


def sample_class_conditional(gaussians: Dict[int, LatentGaussian], per_class: int,
                             seed: Optional[int] = None):
    """Returns (z, y): per_class samples for each class, z (C*per_class, d), y (C*per_class,)."""
    rng = np.random.default_rng(seed)
    zs, ys = [], []
    for c in sorted(gaussians):
        zs.append(gaussians[c].sample(per_class, rng=rng))
        ys.append(np.full(per_class, c, dtype=np.int64))
    return np.concatenate(zs), np.concatenate(ys)


def encode_mu(encode_fn, images: np.ndarray, batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    """Encode uint8/float images (N,3,64,64 or N,64,64,3) -> posterior means (N,d), NO augmentation.

    `encode_fn(x)` must be the frozen VAE's mu head (e.g. VAEFeatureEncoder) returning (B,d).
    """
    import torch
    x = np.asarray(images)
    if x.ndim == 4 and x.shape[-1] == 3:
        x = x.transpose(0, 3, 1, 2)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size]))
            b = (b.float() / 255.0) if b.dtype == torch.uint8 else b.float()
            outs.append(encode_fn(b.to(device)).float().cpu().numpy())
    return np.concatenate(outs)


# ---------------------------------------------------------------------------
# Repo-specific helpers (khalifa/vae-comparison layout: src.models.vae.ConvVAE,
# checkpoint dict {"model": state_dict, "config": {...}}, images uint8 (N,64,64,3), scaled /255).
# ---------------------------------------------------------------------------
def load_frozen_vae(ckpt_path, expected_sha256: Optional[str] = None, device: str = "cpu"):
    """Load the carried-over M1 ConvVAE, verify its SHA-256, freeze it, return (vae, latent_dim)."""
    import hashlib
    import torch
    from src.models.vae import ConvVAE

    if expected_sha256 is not None:
        h = hashlib.sha256()
        with open(ckpt_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {ckpt_path}: {h.hexdigest()}")
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck["config"]
    d = int(cfg["latent_dim"])
    vae = ConvVAE(latent_dim=d, channels=tuple(cfg["channels"])).to(device)
    vae.load_state_dict(ck["model"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, d


def encode_train_mu(vae, train_images_uint8: np.ndarray, batch_size: int = 256,
                    device: str = "cpu") -> np.ndarray:
    """TRAIN mu codes, once, no augmentation. Uses vae.encode(x, sample=False) == mu."""
    return encode_mu(lambda x: vae.encode(x, sample=False), train_images_uint8, batch_size, device)


@dataclass
class DecodeHelper:
    vae: object
    device: str = "cpu"

    def __call__(self, z: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Decode (n,d) latents -> (n,64,64,3) float32 in [0,1] (Sigmoid decoder)."""
        import torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(z), batch_size):
                zb = torch.from_numpy(np.ascontiguousarray(z[i:i + batch_size])).float().to(self.device)
                outs.append(self.vae.decode(zb).permute(0, 2, 3, 1).cpu().numpy())
        return np.concatenate(outs)
