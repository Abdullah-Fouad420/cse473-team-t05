"""Unit tests for Step 3 latent space analysis and visualization (Khalifa)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.latent_space import (
    analyze_class_overlap,
    compute_latent_stats,
    compute_latent_traversals,
    compute_pca_2d,
    compute_tsne_2d,
    compute_umap_2d,
    extract_val_latents,
    linear_interpolate,
    load_val_split,
    load_winner_autoencoder,
    run_step3_analysis,
    slerp_interpolate,
)
from src.models.autoencoder import ConvAutoencoder


def test_load_val_split_never_reads_test_keys(tmp_path: Path, monkeypatch) -> None:
    npz_path = tmp_path / "val_only.npz"
    rng = np.random.default_rng(7)
    val_imgs = rng.integers(0, 256, size=(20, 64, 64, 3), dtype=np.uint8)
    val_lbls = np.arange(20, dtype=np.int64) % 10
    np.savez(
        npz_path,
        val_images=val_imgs,
        val_labels=val_lbls,
        test_images=np.zeros((5, 64, 64, 3), dtype=np.uint8),
        test_labels=np.zeros(5, dtype=np.int64),
    )

    accessed_keys = []
    orig_load = np.load

    class SpyNpz:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self._inner.close()

        def __getitem__(self, key):
            accessed_keys.append(key)
            return self._inner[key]

    monkeypatch.setattr(np, "load", lambda *a, **kw: SpyNpz(orig_load(*a, **kw)))

    imgs, lbls = load_val_split(npz_path)
    assert np.array_equal(imgs, val_imgs)
    assert np.array_equal(lbls, val_lbls)
    assert set(accessed_keys) == {"val_images", "val_labels"}
    assert "test_images" not in accessed_keys and "test_labels" not in accessed_keys


def test_extract_val_latents_shape_eval_mode_and_determinism() -> None:
    torch.manual_seed(42)
    model = ConvAutoencoder(latent_dim=16).train()
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 256, size=(12, 64, 64, 3), dtype=np.uint8)

    res1 = extract_val_latents(model, imgs, device="cpu", batch_size=5)
    assert not model.training
    res2 = extract_val_latents(model, imgs, device="cpu", batch_size=12)

    assert res1["z"].shape == (12, 16)
    assert res1["z"].dtype == np.float32
    assert res1["val_mse"] >= 0.0
    assert np.allclose(res1["z"], res2["z"], atol=1e-6)
    assert abs(res1["val_mse"] - res2["val_mse"]) < 1e-7


def test_load_winner_autoencoder_supports_both_ckpt_keys(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base = ConvAutoencoder(latent_dim=16)

    p_michelle = tmp_path / "michelle.pt"
    p_abdullah = tmp_path / "abdullah.pt"
    torch.save({"model": base.state_dict()}, p_michelle)
    torch.save({"model_state_dict": base.state_dict()}, p_abdullah)

    m1 = load_winner_autoencoder(p_michelle, latent_dim=16, device="cpu")
    m2 = load_winner_autoencoder(p_abdullah, latent_dim=16, device="cpu")
    assert not m1.training and not m2.training
    for k in base.state_dict():
        assert torch.equal(m1.state_dict()[k], base.state_dict()[k])
        assert torch.equal(m2.state_dict()[k], base.state_dict()[k])


def test_compute_latent_stats_variance_ranking() -> None:
    rng = np.random.default_rng(123)
    z = rng.normal(0.0, 1.0, size=(100, 10)).astype(np.float32)
    z[:, 5] = rng.normal(1.0, 8.0, size=100)
    z[:, 2] = rng.normal(-2.0, 4.0, size=100)
    z[:, 0] = rng.normal(0.5, 2.5, size=100)
    z[:, 7:] = rng.normal(0.0, 1e-3, size=(100, 3)).astype(np.float32)

    stats = compute_latent_stats(z)
    assert stats["n_samples"] == 100 and stats["latent_dim"] == 10
    assert list(stats["var_order"][:3]) == [5, 2, 0]
    assert stats["n_near_dead_dims"] == 3
    assert 1.0 <= stats["effective_dim_pr"] <= 10.0
    assert 0.0 < stats["pca_cumvar"]["2"] <= 1.0


def test_projections_shapes_reproducibility_and_unsupervised() -> None:
    rng = np.random.default_rng(42)
    z = rng.normal(size=(40, 16)).astype(np.float32)

    pca_coords, pca_var = compute_pca_2d(z)
    assert pca_coords.shape == (40, 2) and len(pca_var) == 2

    tsne1 = compute_tsne_2d(z, perplexity=10.0, seed=42)
    tsne2 = compute_tsne_2d(z, perplexity=10.0, seed=42)
    assert tsne1.shape == (40, 2)
    assert np.all(np.isfinite(tsne1))
    assert np.allclose(tsne1, tsne2, atol=1e-5)

    u1 = compute_umap_2d(z, n_neighbors=8, seed=42)
    if u1 is not None:
        assert u1.shape == (40, 2)
        assert np.all(np.isfinite(u1))


def test_analyze_class_overlap_finds_true_overlapping_pair() -> None:
    rng = np.random.default_rng(99)
    n_per = 15
    d = 12
    class_names = ["alpha", "beta", "gamma", "delta"]
    # Class 1 & 3 share the same cluster center -> true overlap; 0 and 2 are far away
    c0 = rng.normal(0.0, 0.25, (n_per, d)); c0[:, 0] += 12.0
    c1 = rng.normal(0.0, 0.45, (n_per, d))
    c2 = rng.normal(0.0, 0.25, (n_per, d)); c2[:, 1] -= 14.0
    c3 = rng.normal(0.0, 0.45, (n_per, d)); c3[:, 2] += 0.1

    z = np.vstack([c0, c1, c2, c3]).astype(np.float32)
    labels = np.repeat(np.arange(4), n_per)

    overlap = analyze_class_overlap(z, labels, class_names, k=5, top_pairs=2, examples_per_pair=3)
    top_pair = overlap["overlapping_pairs"][0]
    assert {top_pair["class_a"], top_pair["class_b"]} == {1, 3}
    assert top_pair["sym_knn_rate"] > 0.2
    assert len(overlap["top_overlap_examples"][0]["closest_examples"]) == 3
    far_pair = overlap["separated_pairs"][0]
    assert {far_pair["class_a"], far_pair["class_b"]} == {0, 2}


def test_latent_traversals_isolation_bounds_and_center() -> None:
    torch.manual_seed(0)
    model = ConvAutoencoder(latent_dim=16).eval()
    z_base = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
    z_mean = np.zeros(16, dtype=np.float32)
    z_std = np.full(16, 0.4, dtype=np.float32)
    dims = [3, 7, 11]
    alphas = np.linspace(-3.0, 3.0, 7, dtype=np.float32)

    trav = compute_latent_traversals(
        model, z_base, dims, z_mean, z_std, alphas=alphas, mode="std_offset", device="cpu"
    )
    z_grid = trav["z_grid"]
    assert z_grid.shape == (3, 7, 16)
    assert trav["images"].shape == (3, 7, 3, 64, 64)

    for r, d in enumerate(dims):
        for other in range(16):
            if other != d:
                assert np.allclose(z_grid[r, :, other], z_base[other])
        assert np.isclose(z_grid[r, 0, d], z_base[d] - 3.0 * z_std[d], atol=1e-6)
        assert np.isclose(z_grid[r, -1, d], z_base[d] + 3.0 * z_std[d], atol=1e-6)

        with torch.no_grad():
            expected_center = model.decode(torch.from_numpy(z_base[None, :])).clamp(0, 1).numpy()[0]
        assert np.allclose(trav["images"][r, 3], expected_center, atol=1e-6)


def test_lerp_and_slerp_endpoints_and_properties() -> None:
    za = np.array([3.0, 0.0, 4.0], dtype=np.float32)
    zb = np.array([0.0, 4.0, 3.0], dtype=np.float32)  # both norm 5.0

    ts, lerp = linear_interpolate(za, zb, n_steps=9)
    assert np.allclose(lerp[0], za) and np.allclose(lerp[-1], zb)
    assert np.allclose(lerp[4], 0.5 * (za + zb))
    assert np.isclose(ts[4], 0.5)

    _, slerp = slerp_interpolate(za, zb, n_steps=9)
    assert np.allclose(slerp[0], za, atol=1e-5)
    assert np.allclose(slerp[-1], zb, atol=1e-5)
    norms = np.linalg.norm(slerp, axis=1)
    assert np.allclose(norms, 5.0, atol=1e-5)

    # Collinear fallback should stay finite and hit endpoints
    _, slerp_col = slerp_interpolate(za, 2.0 * za, n_steps=5)
    assert np.all(np.isfinite(slerp_col))
    assert np.allclose(slerp_col[0], za, atol=1e-5)
    assert np.allclose(slerp_col[-1], 2.0 * za, atol=1e-5)


def test_visualization_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n_val = 40
    val_imgs = rng.integers(0, 256, size=(n_val, 64, 64, 3), dtype=np.uint8)
    val_lbls = np.repeat(np.arange(10), 4).astype(np.int64)

    npz_path = tmp_path / "dataset_64x64.npz"
    np.savez(npz_path, val_images=val_imgs, val_labels=val_lbls)

    cfg_path = tmp_path / "base.yaml"
    cfg_lines = ["data:", "  classes:"]
    for i in range(10):
        cfg_lines.append(f'    {i}: {{ wnid: "n{i:08d}", name: "class_{i}" }}')
    cfg_path.write_text("\n".join(cfg_lines), encoding="utf-8")

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    run_id = "smoke_ae"
    (runs_dir / f"{run_id}.json").write_text(
        json.dumps({"run_id": run_id, "config": {"latent_dim": 16, "channels": [32, 64, 128]}}),
        encoding="utf-8",
    )
    sel_path = tmp_path / "ae_selection.json"
    sel_path.write_text(json.dumps({"winner": run_id}), encoding="utf-8")

    ckpt_dir = tmp_path / "checkpoints"
    (ckpt_dir / run_id).mkdir(parents=True)
    model = ConvAutoencoder(latent_dim=16)
    torch.save({"model": model.state_dict()}, ckpt_dir / run_id / "last_ckpt.pt")

    res_dir = tmp_path / "results"
    summary = run_step3_analysis(
        data_path=npz_path,
        ckpt_dir=ckpt_dir,
        config_path=cfg_path,
        selection_path=sel_path,
        runs_dir=runs_dir,
        results_dir=res_dir,
        n_traversal_dims=5,
        traversal_steps=5,
        interp_steps=5,
        device="cpu",
        skip_hash_check=True,
    )

    assert summary["val_split"]["n_samples"] == n_val
    assert (res_dir / "step3_latent_analysis.json").is_file()
    for fname in (
        "fig4a_latent_map.png",
        "fig4b_overlapping_classes.png",
        "fig4c_latent_traversals.png",
        "fig4d_latent_interpolations.png",
        "fig4_latent_analysis.png",
    ):
        p = res_dir / "figures" / fname
        assert p.is_file() and p.stat().st_size > 1000, f"Missing/empty figure {p}"
