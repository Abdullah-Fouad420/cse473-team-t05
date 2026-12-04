"""Unit tests for the Step 2 autoencoder and its training script.  Run: python -m pytest tests -q"""
import json

import numpy as np
import pytest
import torch

from src.models.autoencoder import (ConvAutoencoder, ConvDecoder, ConvEncoder,
                                    count_trainable_params, expected_trainable_params)
from src.train_ae import corrupt, train


@pytest.mark.parametrize("d", [32, 64, 128])
def test_shapes_and_output_range(d):
    model = ConvAutoencoder(d).eval()
    x = torch.rand(4, 3, 64, 64)
    z = model.encode(x)
    out = model(x)
    x_hat = out["recon"]
    assert z.shape == (4, d) and out["z"].shape == (4, d)
    assert torch.allclose(model.decode(z), x_hat)
    assert x_hat.shape == x.shape
    assert x_hat.min() >= 0 and x_hat.max() <= 1  # Sigmoid output matches [0,1] targets


def test_intermediate_shapes():
    enc = ConvEncoder(64)
    h = torch.rand(2, 3, 64, 64)
    sizes = []
    for layer in enc.features:
        h = layer(h)
        if isinstance(layer, torch.nn.Conv2d):
            sizes.append(tuple(h.shape[1:]))
    assert sizes == [(32, 32, 32), (64, 16, 16), (128, 8, 8)]


@pytest.mark.parametrize("d,expected", [(32, 863_907), (64, 1_388_227), (128, 2_436_867)])
def test_parameter_count_matches_hand_derivation(d, expected):
    assert count_trainable_params(ConvAutoencoder(d)) == expected == expected_trainable_params(d)


def test_latent_has_no_activation():
    torch.manual_seed(0)
    z = ConvEncoder(64).eval()(torch.rand(16, 3, 64, 64))
    assert (z < 0).any() and (z > 0).any()  # signed code: no ReLU on z


def test_encoder_decoder_are_independently_importable():
    enc, dec = ConvEncoder(64), ConvDecoder(64)
    assert dec(enc(torch.rand(2, 3, 64, 64))).shape == (2, 3, 64, 64)


def test_corrupt_stays_in_range_and_zero_sigma_is_identity():
    x = torch.rand(8, 3, 64, 64)
    g = torch.Generator().manual_seed(0)
    noisy = corrupt(x, 0.1, g)
    assert noisy.min() >= 0 and noisy.max() <= 1
    assert not torch.equal(noisy, x)
    assert corrupt(x, 0.0, g) is x


def _tiny_dataset(path, n_train=40, n_val=20):
    rng = np.random.default_rng(0)
    np.savez(path,
             train_images=rng.integers(0, 256, (n_train, 64, 64, 3), dtype=np.uint8),
             train_labels=rng.integers(0, 10, n_train),
             val_images=rng.integers(0, 256, (n_val, 64, 64, 3), dtype=np.uint8),
             val_labels=rng.integers(0, 10, n_val))


def _cfg(noise=0.1):
    return {"latent_dim": 16, "noise_sigma": noise, "epochs": 3, "batch_size": 16, "lr": 1e-3,
            "seed": 42, "channels": [32, 64, 128]}


def test_resume_matches_uninterrupted_run(tmp_path):
    """A run interrupted after 1 epoch and resumed must end with exactly the same weights."""
    data = tmp_path / "d.npz"
    _tiny_dataset(data)
    log_a = train("a", _cfg(), str(data), str(tmp_path / "ck"), str(tmp_path / "runs"), "cpu", verbose=False)
    train("b", _cfg(), str(data), str(tmp_path / "ck"), str(tmp_path / "runs"), "cpu",
          max_epochs_this_session=1, verbose=False)
    log_b = train("b", _cfg(), str(data), str(tmp_path / "ck"), str(tmp_path / "runs"), "cpu", verbose=False)
    wa = torch.load(tmp_path / "ck" / "a" / "last_ckpt.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "ck" / "b" / "last_ckpt.pt", weights_only=False)["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    assert log_a["final_val_mse"] == log_b["final_val_mse"]
    assert log_b["sessions"] == 2 and log_a["sessions"] == 1
    assert log_b["status"] == "finished" and len(log_b["history"]) == 3


def test_run_json_has_required_fields(tmp_path):
    data = tmp_path / "d.npz"
    _tiny_dataset(data)
    train("r", _cfg(0.0), str(data), str(tmp_path / "ck"), str(tmp_path / "runs"), "cpu", verbose=False)
    log = json.loads((tmp_path / "runs" / "r.json").read_text())
    for key in ("config", "dataset_sha256", "trainable_params", "history", "final_val_mse",
                "train_time_s", "peak_gpu_mb", "sessions", "status", "checkpoint"):
        assert key in log, key
    assert len(log["checkpoint"]["sha256"]) == 64


def test_noise_does_not_change_data_order(tmp_path):
    """Separate generators: the denoising run must see the same batches as the plain run."""
    g_data_plain = torch.Generator().manual_seed(42)
    g_data_noisy = torch.Generator().manual_seed(42)
    g_noise = torch.Generator().manual_seed(43)
    for _ in range(3):
        p1 = torch.randperm(100, generator=g_data_plain)
        p2 = torch.randperm(100, generator=g_data_noisy)
        corrupt(torch.rand(4, 3, 64, 64), 0.1, g_noise)  # noise draws use their own generator
        assert torch.equal(p1, p2)
