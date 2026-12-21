import numpy as np
import pytest

from src.generation.latent_gaussian import (
    LeakageError, fit_class_gaussians, fit_gaussian, sample_class_conditional,
    sample_standard_normal,
)

D = 128


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n_train, n_val = 2000, 300
    mu = rng.normal(size=(n_train + n_val, D)) * rng.uniform(0.5, 3, D)
    labels = rng.integers(0, 10, n_train + n_val)
    return mu, labels, np.arange(n_train), np.arange(n_train, n_train + n_val)


def test_train_only_fit_ignores_non_train_rows(toy):
    mu, _, tr, _ = toy
    g1 = fit_gaussian(mu[tr], "full", indices=tr, allowed_indices=tr)
    mu2 = mu.copy(); mu2[2000:] += 1e3          # corrupt VAL rows
    g2 = fit_gaussian(mu2[tr], "full", indices=tr, allowed_indices=tr)
    np.testing.assert_allclose(g1.mean, g2.mean)
    np.testing.assert_allclose(g1.cov, g2.cov)
    np.testing.assert_allclose(g1.mean, mu[tr].mean(0))


def test_leakage_raises(toy):
    mu, _, tr, va = toy
    with pytest.raises(LeakageError):
        fit_gaussian(mu[va], indices=va, allowed_indices=tr)
    with pytest.raises(LeakageError):
        fit_gaussian(mu, indices=np.arange(len(mu)), allowed_indices=tr)


def test_partial_guard_args_rejected(toy):
    mu, _, tr, _ = toy
    with pytest.raises(ValueError):
        fit_gaussian(mu[tr], indices=tr)


@pytest.mark.parametrize("cov_type", ["full", "diag", "ledoit_wolf"])
def test_sampling_shape_dtype_no_nan(toy, cov_type):
    mu, _, tr, _ = toy
    g = fit_gaussian(mu[tr], cov_type)
    z = g.sample(64, seed=1)
    assert z.shape == (64, D) and z.dtype == np.float32
    assert np.isfinite(z).all()
    assert np.isfinite(g.chol).all()
    np.testing.assert_allclose(g.chol @ g.chol.T, g.cov + g.jitter * np.eye(D), atol=1e-6)


def test_samples_recover_moments(toy):
    mu, _, tr, _ = toy
    g = fit_gaussian(mu[tr], "full")
    z = g.sample(50000, seed=2)
    np.testing.assert_allclose(z.mean(0), g.mean, atol=0.1)
    assert np.abs(np.cov(z, rowvar=False) - g.cov).max() < 0.5


def test_deterministic_given_seed(toy):
    mu, _, tr, _ = toy
    g = fit_gaussian(mu[tr])
    np.testing.assert_array_equal(g.sample(8, seed=5), g.sample(8, seed=5))


def test_dead_dimensions_still_cholesky():
    # mimics beta=4 VAE: 12 collapsed dims (~0 variance) -> singular covariance
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(1000, D)); mu[:, :12] = 0.0
    g = fit_gaussian(mu, "full")
    assert np.isfinite(g.sample(16, seed=0)).all()


def test_fewer_samples_than_dims_needs_shrinkage_but_works():
    # Step 5 regime: ~115 codes/class < d=128
    rng = np.random.default_rng(0)
    mu = rng.normal(size=(115, D))
    for t in ("diag", "ledoit_wolf", "full"):
        assert np.isfinite(fit_gaussian(mu, t).sample(8, seed=0)).all()


def test_class_gaussians_and_conditional_sampling(toy):
    mu, labels, tr, _ = toy
    gs = fit_class_gaussians(mu[tr], labels[tr], "ledoit_wolf", indices=tr, allowed_indices=tr)
    assert sorted(gs) == list(range(10))
    z, y = sample_class_conditional(gs, per_class=7, seed=0)
    assert z.shape == (70, D) and y.shape == (70,) and np.isfinite(z).all()
    assert (np.bincount(y) == 7).all()


def test_class_gaussian_leakage(toy):
    mu, labels, tr, va = toy
    with pytest.raises(LeakageError):
        fit_class_gaussians(mu[va], labels[va], indices=va, allowed_indices=tr)


def test_nan_input_rejected():
    mu = np.random.default_rng(0).normal(size=(50, D)); mu[3, 4] = np.nan
    with pytest.raises(ValueError):
        fit_gaussian(mu)


def test_standard_normal_baseline():
    z = sample_standard_normal(64, D, seed=0)
    assert z.shape == (64, D) and np.isfinite(z).all()
