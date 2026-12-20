"""Unit tests verifying numerical equivalence and contracts of AdamWScratch (Milestone 2 Step 2)."""
from __future__ import annotations

import copy

import pytest
import torch

from src.models.m2_classifiers import build_m2_classifier
from src.optim.adamw_scratch import AdamWScratch, run_equivalence_verification
from src.train_m2_classifier import build_warmup_cosine_scheduler


@pytest.mark.parametrize("weight_decay", [0.0, 1e-2, 1e-1])
@pytest.mark.parametrize("lr", [1e-3, 3e-3])
def test_adamw_scratch_matches_torch_float32(lr: float, weight_decay: float) -> None:
    """Every step over a 15-step MLP trajectory must stay within <= 1e-6 of torch.optim.AdamW."""
    rows = run_equivalence_verification(
        num_steps=15,
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=weight_decay,
        seed=42,
        dtype=torch.float32,
    )
    assert len(rows) == 15
    for row in rows:
        assert row["max_abs_diff"] <= 1e-6, (
            f"Step {row['step']} exceeded 1e-6 tolerance: {row['max_abs_diff']:.3e}"
        )


def test_adamw_scratch_matches_torch_float64_high_precision() -> None:
    """In float64, AdamWScratch and torch.optim.AdamW must agree to near machine precision."""
    rows = run_equivalence_verification(
        num_steps=10,
        lr=3e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=2e-2,
        seed=7,
        dtype=torch.float64,
    )
    max_diff = max(r["max_abs_diff"] for r in rows)
    assert max_diff <= 1e-12, f"float64 max_abs_diff too large: {max_diff:.3e}"


def test_adamw_scratch_matches_torch_on_small_resnet_with_scheduler() -> None:
    """Verify exact equivalence on Step 1's winning SmallResNet + warmup-cosine scheduler."""
    torch.manual_seed(42)
    model_lib = build_m2_classifier("small_resnet", num_classes=10, dropout=0.0)
    model_own = build_m2_classifier("small_resnet", num_classes=10, dropout=0.0)
    model_own.load_state_dict(copy.deepcopy(model_lib.state_dict()))

    opt_lib = torch.optim.AdamW(model_lib.parameters(), lr=3e-3, weight_decay=1e-2)
    opt_own = AdamWScratch(model_own.parameters(), lr=3e-3, weight_decay=1e-2)

    sched_lib = build_warmup_cosine_scheduler(opt_lib, max_steps=20, warmup_steps=5)
    sched_own = build_warmup_cosine_scheduler(opt_own, max_steps=20, warmup_steps=5)

    gen = torch.Generator().manual_seed(99)
    for step in range(1, 6):
        x = torch.randn(4, 3, 64, 64, generator=gen)
        y = torch.randint(0, 10, (4,), generator=gen)

        opt_lib.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model_lib(x), y).backward()
        opt_lib.step()
        sched_lib.step()

        opt_own.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model_own(x), y).backward()
        opt_own.step()
        sched_own.step()

        max_diff = max(
            float((a - b).abs().max().item())
            for a, b in zip(model_lib.parameters(), model_own.parameters())
        )
        assert max_diff <= 1e-6, f"SmallResNet step {step} diff={max_diff:.3e}"


def test_decoupled_weight_decay_differs_from_coupled_l2_adam() -> None:
    """Confirm AdamWScratch applies decoupled weight decay (distinct from L2-coupled Adam)."""
    w_init = torch.tensor([2.0, -3.0, 0.5], dtype=torch.float64)
    grad = torch.tensor([0.1, -0.2, 0.4], dtype=torch.float64)

    p_adamw = torch.nn.Parameter(w_init.clone())
    p_adam = torch.nn.Parameter(w_init.clone())

    opt_adamw = AdamWScratch([p_adamw], lr=0.1, weight_decay=0.5)
    opt_adam = torch.optim.Adam([p_adam], lr=0.1, weight_decay=0.5)

    p_adamw.grad = grad.clone()
    p_adam.grad = grad.clone()
    opt_adamw.step()
    opt_adam.step()

    # Decoupled weight decay shrinks weights proportionally to w_init; coupled Adam folds it into grad.
    assert not torch.allclose(p_adamw.data, p_adam.data, atol=1e-3)


def test_zero_gradient_still_applies_pure_decoupled_decay() -> None:
    """When g_t = 0, AdamWScratch must reduce weights strictly to theta * (1 - lr * wd)."""
    p = torch.nn.Parameter(torch.tensor([4.0, -2.0], dtype=torch.float64))
    opt = AdamWScratch([p], lr=0.1, weight_decay=0.2)
    p.grad = torch.zeros_like(p)
    opt.step()

    expected = torch.tensor([4.0, -2.0], dtype=torch.float64) * (1.0 - 0.1 * 0.2)
    assert torch.allclose(p.data, expected, atol=1e-15)


def test_none_grad_skipped_and_state_dict_roundtrip() -> None:
    """Parameters with grad=None are untouched; state_dict save/load preserves exact trajectory."""
    p1 = torch.nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    p2 = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float64))
    opt = AdamWScratch([p1, p2], lr=1e-2, weight_decay=1e-2)

    p1.grad = torch.tensor([0.5, -0.5], dtype=torch.float64)
    p2.grad = None
    opt.step()
    assert torch.equal(p2.data, torch.tensor([3.0, 4.0], dtype=torch.float64))

    # Save/reload state_dict into a fresh optimizer and verify next step matches uninterrupted run.
    p1_clone = torch.nn.Parameter(p1.data.clone())
    p2_clone = torch.nn.Parameter(p2.data.clone())
    opt_reloaded = AdamWScratch([p1_clone, p2_clone], lr=1e-2, weight_decay=1e-2)
    opt_reloaded.load_state_dict(copy.deepcopy(opt.state_dict()))

    next_grad = torch.tensor([-0.25, 0.75], dtype=torch.float64)
    p1.grad = next_grad.clone()
    p1_clone.grad = next_grad.clone()
    opt.step()
    opt_reloaded.step()

    assert torch.allclose(p1.data, p1_clone.data, atol=1e-15)


def test_invalid_hyperparameters_raise_value_error() -> None:
    p = [torch.nn.Parameter(torch.ones(2))]
    with pytest.raises(ValueError):
        AdamWScratch(p, lr=-1e-3)
    with pytest.raises(ValueError):
        AdamWScratch(p, eps=-1e-8)
    with pytest.raises(ValueError):
        AdamWScratch(p, betas=(1.0, 0.999))
    with pytest.raises(ValueError):
        AdamWScratch(p, betas=(0.9, -0.1))
    with pytest.raises(ValueError):
        AdamWScratch(p, weight_decay=-0.01)
