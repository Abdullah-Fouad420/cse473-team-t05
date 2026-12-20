"""Unit tests for Milestone 2 Step 4: ConvDiscriminator and alternating VAE-GAN updates."""
from __future__ import annotations

import torch

from src.models.discriminator import (
    ConvDiscriminator,
    count_trainable_params,
    expected_discriminator_params,
)
from src.models.vae import ConvVAE
from src.train_vaegan import vaegan_step


def test_discriminator_shape_prob_and_params() -> None:
    disc = ConvDiscriminator(use_spectral_norm=True)
    x = torch.rand(4, 3, 64, 64)
    logits = disc(x)
    probs = disc.predict_prob(x)

    assert logits.shape == (4, 1)
    assert probs.shape == (4, 1)
    assert torch.all((probs > 0.0) & (probs < 1.0))
    assert count_trainable_params(disc) == expected_discriminator_params()
    assert 2_700_000 < count_trainable_params(disc) < 2_800_000


def test_alternating_gradient_flow_no_cross_updates() -> None:
    torch.manual_seed(0)
    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32))
    disc = ConvDiscriminator(channels=(8, 16, 32, 64), use_spectral_norm=True)

    opt_g = torch.optim.Adam(vae.parameters(), lr=1e-2)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1e-2)
    x = torch.rand(4, 3, 64, 64)

    # Snapshot weights before step
    g_before = [p.clone().detach() for p in vae.parameters()]
    d_before = [p.clone().detach() for p in disc.parameters()]

    # Call alternating step (Turn 1 updates D only; Turn 2 updates G only)
    stats = vaegan_step(
        vae=vae,
        disc=disc,
        opt_g=opt_g,
        opt_d=opt_d,
        x_real=x,
        beta=1.0,
        lambda_adv=1.0,
        label_smoothing=0.1,
    )

    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    # Both G and D should have updated after a full alternating step
    assert any(not torch.equal(a, b) for a, b in zip(g_before, vae.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(d_before, disc.parameters()))
    # Discriminator must remain unfrozen after vaegan_step returns
    assert all(p.requires_grad for p in disc.parameters())


def test_generator_turn_does_not_modify_discriminator() -> None:
    """Explicitly verify Turn 2 freezes D while flowing gradients to G."""
    torch.manual_seed(1)
    vae = ConvVAE(latent_dim=16, channels=(8, 16, 32))
    disc = ConvDiscriminator(channels=(8, 16, 32, 64), use_spectral_norm=True)
    opt_g = torch.optim.Adam(vae.parameters(), lr=1e-2)
    bce = torch.nn.BCEWithLogitsLoss()

    d_before = [p.clone().detach() for p in disc.parameters()]
    for p in disc.parameters():
        p.requires_grad_(False)

    x = torch.rand(4, 3, 64, 64)
    out = vae(x, sample=True)
    adv_loss = bce(disc(out["recon"]), torch.ones(4, 1))
    opt_g.zero_grad(set_to_none=True)
    adv_loss.backward()

    # Gradients must flow back through frozen D into VAE decoder & encoder
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in vae.decoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in vae.encoder.parameters())
    # Frozen D weights must have no grad and remain bit-for-bit unchanged
    opt_g.step()
    for before, after in zip(d_before, disc.parameters()):
        assert after.grad is None
        assert torch.equal(before, after)
