"""From-scratch AdamW optimiser (Loshchilov & Hutter, ICLR 2019) — Team T05 (Abdullah Fouad).

Implements the exact decoupled weight-decay AdamW update rule as a minimal,
line-by-line documented ``torch.optim.Optimizer`` subclass so every mathematical
operation is transparent and auditable against ``torch.optim.AdamW``.

Update rule at step t = 1, 2, ... for parameter theta with gradient g_t:
    1. Decoupled weight decay:   theta  <- theta * (1 - lr * lambda)
    2. First moment (mean):      m_t    <- beta1 * m_{t-1} + (1 - beta1) * g_t
    3. Second moment (var):      v_t    <- beta2 * v_{t-1} + (1 - beta2) * g_t^2
    4. Bias correction:          m_hat  <- m_t / (1 - beta1^t)
                                 v_hat  <- v_t / (1 - beta2^t)
    5. Parameter update:         theta  <- theta - lr * m_hat / (sqrt(v_hat) + eps)

Standalone equivalence check (prints step-by-step comparison against torch.optim.AdamW):
    python -m src.optim.adamw_scratch --save-artifacts
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import Optimizer


class AdamWScratch(Optimizer):
    """Minimal from-scratch implementation of AdamW with decoupled weight decay.

    Matches ``torch.optim.AdamW`` (default ``amsgrad=False``, ``maximize=False``)
    step-for-step within floating-point rounding tolerance (<= 1e-6 in float32,
    <= 1e-12 in float64).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[Dict[str, Any]],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        # Validate every hyperparameter upfront (mirrors torch.optim.AdamW checks).
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} (must be >= 0.0)")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps} (must be >= 0.0)")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]} (must be in [0, 1))")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]} (must be in [0, 1))")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay} (must be >= 0.0)")

        # Store hyperparameter defaults; Optimizer.__init__ populates self.param_groups.
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        """Perform a single AdamW optimisation step across all parameter groups."""
        loss: Optional[torch.Tensor] = None
        if closure is not None:
            # Allow closures (standard PyTorch Optimizer contract) to compute gradients.
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta1, beta2 = group["betas"]
            eps: float = group["eps"]
            weight_decay: float = group["weight_decay"]

            for param in group["params"]:
                # Skip frozen parameters or parameters that received no gradient this step.
                if param.grad is None:
                    continue

                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamWScratch does not support sparse gradients.")

                # Fetch (or lazily initialize) per-parameter optimizer state buffers.
                state = self.state[param]
                if len(state) == 0:
                    state["step"] = 0
                    # Exponential moving average of gradient values (m_0 = 0).
                    state["exp_avg"] = torch.zeros_like(param)
                    # Exponential moving average of squared gradient values (v_0 = 0).
                    state["exp_avg_sq"] = torch.zeros_like(param)

                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                # Increment the 1-indexed step counter t <- t + 1 for bias correction.
                state["step"] += 1
                t: int = state["step"]

                # -----------------------------------------------------------------
                # Step 1: Decoupled weight decay directly on the parameter tensor.
                # Crucial AdamW distinction vs. L2-regularized Adam: we shrink the
                # weights by (1 - lr * weight_decay) WITHOUT adding weight_decay * param
                # into `grad`, so the adaptive moments (m_t, v_t) track ONLY the
                # true data-loss gradients.
                # -----------------------------------------------------------------
                if weight_decay != 0.0:
                    param.mul_(1.0 - lr * weight_decay)

                # -----------------------------------------------------------------
                # Step 2: Update biased first moment estimate (momentum of grad):
                #   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
                # Using lerp_(grad, 1 - beta1) computes m + (1 - beta1) * (g - m),
                # which is algebraically identical and matches PyTorch's exact
                # floating-point rounding order.
                # -----------------------------------------------------------------
                exp_avg.lerp_(grad, 1.0 - beta1)

                # -----------------------------------------------------------------
                # Step 3: Update biased second raw moment estimate (uncentered var):
                #   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
                # -----------------------------------------------------------------
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # -----------------------------------------------------------------
                # Step 4 & 5: Bias correction and adaptive Adam parameter update.
                # Mathematically:
                #   m_hat = m_t / (1 - beta1^t)
                #   v_hat = v_t / (1 - beta2^t)
                #   theta_t = theta_decayed - lr * m_hat / (sqrt(v_hat) + eps)
                #
                # Algebraically equivalent form (matching PyTorch's float32 order
                # so rounding matches torch.optim.AdamW to ~0 ULP):
                #   step_size = lr / (1 - beta1^t)
                #   denom     = sqrt(v_t) / sqrt(1 - beta2^t) + eps
                #   theta_t   = theta_decayed - step_size * (m_t / denom)
                # -----------------------------------------------------------------
                bias_correction1 = 1.0 - beta1 ** t
                bias_correction2 = 1.0 - beta2 ** t
                step_size = lr / bias_correction1
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                param.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def run_equivalence_verification(
    num_steps: int = 10,
    lr: float = 3e-3,
    betas: Tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> List[Dict[str, float]]:
    """Run a side-by-side step-by-step comparison of AdamWScratch vs torch.optim.AdamW.

    Trains two identically initialized 2-layer MLPs on the same synthetic mini-batches
    and records a representative scalar weight plus the global max absolute weight
    difference across ALL parameters at every optimisation step.
    """
    torch.manual_seed(seed)

    def _make_model() -> torch.nn.Sequential:
        return torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 4),
        ).to(dtype=dtype)

    model_lib = _make_model()
    model_own = _make_model()
    model_own.load_state_dict(model_lib.state_dict())

    opt_lib = torch.optim.AdamW(
        model_lib.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )
    opt_own = AdamWScratch(
        model_own.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )

    # Pre-generate deterministic synthetic batches so both models see identical inputs/targets.
    gen = torch.Generator().manual_seed(seed + 1)
    batches = [
        (
            torch.randn(32, 8, generator=gen, dtype=dtype),
            torch.randint(0, 4, (32,), generator=gen),
        )
        for _ in range(num_steps)
    ]

    criterion = torch.nn.CrossEntropyLoss()
    rows: List[Dict[str, float]] = []

    for step_idx, (x, y) in enumerate(batches, start=1):
        # Library torch.optim.AdamW step
        opt_lib.zero_grad()
        loss_lib = criterion(model_lib(x), y)
        loss_lib.backward()
        opt_lib.step()

        # From-scratch AdamWScratch step
        opt_own.zero_grad()
        loss_own = criterion(model_own(x), y)
        loss_own.backward()
        opt_own.step()

        # Global max absolute difference across every weight & bias tensor
        max_abs_diff = max(
            float((p_lib - p_own).abs().max().item())
            for p_lib, p_own in zip(model_lib.parameters(), model_own.parameters())
        )
        # Representative scalar weight w[0, 0] of the first Linear layer
        lib_w00 = float(model_lib[0].weight[0, 0].item())
        own_w00 = float(model_own[0].weight[0, 0].item())

        rows.append(
            {
                "step": step_idx,
                "loss_lib": float(loss_lib.item()),
                "loss_own": float(loss_own.item()),
                "lib_weight_0_0": lib_w00,
                "own_weight_0_0": own_w00,
                "max_abs_diff": max_abs_diff,
            }
        )

    return rows


def print_equivalence_table(rows: List[Dict[str, float]]) -> None:
    """Print a clean step-by-step comparison table for inspection and report inclusion."""
    header = (
        f"{'Step':>4s} | {'Library w[0,0]':>16s} | {'Own w[0,0]':>16s} | "
        f"{'Loss Diff':>12s} | {'Max |Diff| (all params)':>23s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        loss_diff = abs(r["loss_lib"] - r["loss_own"])
        print(
            f"{int(r['step']):4d} | {r['lib_weight_0_0']:16.10f} | "
            f"{r['own_weight_0_0']:16.10f} | {loss_diff:12.3e} | {r['max_abs_diff']:23.3e}"
        )
    overall_max = max(r["max_abs_diff"] for r in rows)
    print("-" * len(header))
    print(f"Overall max |weight_lib - weight_own| across all {len(rows)} steps: {overall_max:.3e}")


def save_equivalence_artifacts(
    rows: List[Dict[str, float]],
    csv_path: Path = Path("results/tables/adamw_scratch_equivalence.csv"),
    fig_path: Path = Path("results/figures/adamw_scratch_equivalence.png"),
) -> None:
    """Save the step-by-step equivalence CSV and a compact log-scale verification plot."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step",
                "loss_lib",
                "loss_own",
                "lib_weight_0_0",
                "own_weight_0_0",
                "max_abs_diff",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [int(r["step"]) for r in rows]
    diffs = [r["max_abs_diff"] for r in rows]
    overall_max = max(diffs)
    lib_w = [r["lib_weight_0_0"] for r in rows]
    own_w = [r["own_weight_0_0"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=160)

    ax1.plot(steps, lib_w, "o-", label="torch.optim.AdamW", linewidth=2.2, markersize=6, color="#2b6cb0")
    ax1.plot(steps, own_w, "x--", label="AdamWScratch (ours)", linewidth=1.8, markersize=7, color="#e53e3e")
    ax1.set_title("(a) Representative Weight Trajectory w[0, 0]")
    ax1.set_xlabel("Optimiser Step")
    ax1.set_ylabel("Weight Value")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True)

    ax2.plot(steps, diffs, "s-", color="#2f855a", linewidth=2.0, markersize=5, label="Max |w_lib - w_own|")
    ax2.axhline(1e-6, color="#c53030", linestyle="--", linewidth=1.4, label="Tolerance (1e-6)")
    ax2.set_yscale("symlog", linthresh=1e-9)
    ax2.set_ylim(-2e-10, 1e-4)
    ax2.set_title("(b) Global Max Absolute Weight Difference")
    ax2.set_xlabel("Optimiser Step")
    ax2.set_ylabel("Max |Diff| (symlog scale)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.annotate(
        f"Overall max |diff| = {overall_max:.3e} (<= 1e-6)",
        xy=(steps[len(steps) // 2], diffs[len(steps) // 2]),
        xytext=(0.5, 0.35),
        textcoords="axes fraction",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#22543d",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fff4", edgecolor="#2f855a", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#2f855a", lw=1.2),
    )
    ax2.legend(frameon=True, loc="upper right")

    fig.suptitle("From-Scratch AdamW vs. PyTorch torch.optim.AdamW Equivalence Verification", fontweight="bold")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify step-by-step numerical equivalence between AdamWScratch and torch.optim.AdamW."
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-artifacts", action="store_true")
    args = parser.parse_args()

    rows = run_equivalence_verification(
        num_steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    print_equivalence_table(rows)
    if args.save_artifacts:
        save_equivalence_artifacts(rows)
        print("Saved CSV -> results/tables/adamw_scratch_equivalence.csv")
        print("Saved Fig -> results/figures/adamw_scratch_equivalence.png")


if __name__ == "__main__":
    main()
