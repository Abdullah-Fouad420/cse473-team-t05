"""Milestone 2 Step 2 Analysis: Generate Table 2.2 and Figure 2 strictly from results/runs/m2_s2_*.json.

Outputs:
  * results/tables/table_2_2_optimisers.csv
  * results/tables/table_2_2_optimisers.md
  * results/figures/fig2_m2_optimisers.png
      - Panel (a): Best VAL accuracy vs. learning rate (log x-axis) for all 5 optimisers
      - Panel (b): VAL (solid) & TRAIN (faint dashed) accuracy curves vs. steps for the best LR
                   setting of each optimiser, marking each optimiser's step-to-90% point and
                   showing the 3-seed spread band on the overall winner.

Usage:
    python -m src.analysis.m2_step2_report
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.train_m2_optimisers import (
    LOCKED_SWEEP_SEED,
    OPTIMISER_DISPLAY_NAMES,
    OPTIMISER_ORDER,
    compute_steps_to_90pct_best_val_acc,
)

# Colorblind-safe palette & distinct markers for the 5 optimisers
OPT_COLORS: Dict[str, str] = {
    "sgd_nesterov": "#1f77b4",  # blue
    "rmsprop": "#d62728",       # red
    "adam": "#ff7f0e",          # orange
    "nadam": "#9467bd",         # purple
    "adamw": "#2ca02c",         # green
}
OPT_MARKERS: Dict[str, str] = {
    "sgd_nesterov": "o",
    "rmsprop": "s",
    "adam": "^",
    "nadam": "D",
    "adamw": "P",
}

OPT_DEFAULTS_SHORT: Dict[str, str] = {
    "sgd_nesterov": "mom=0.9, nesterov=True, wd=0",
    "rmsprop": "alpha=0.99, eps=1e-8, mom=0, wd=0",
    "adam": "betas=(0.9,0.999), eps=1e-8, wd=0",
    "nadam": "betas=(0.9,0.999), mom_decay=4e-3, wd=0",
    "adamw": "betas=(0.9,0.999), eps=1e-8, wd=0.01",
}

STEP1_REF_VAL_ACC_PCT = 90.23
STEP1_REF_VAL_F1_PCT = 90.14


def _fmt_pct(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val * 100:.2f}"


def _fmt_int(val: Optional[int]) -> str:
    if val is None:
        return "-"
    return str(int(val))


def _fmt_float(val: Optional[float], digits: int = 1) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:.{digits}f}"


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return mean, std


def _load_step2_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.glob("m2_s2_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        # Skip smoke runs if any ever landed here
        if "smoke" in rec.get("run_id", ""):
            continue
        records.append(rec)
    if not records:
        raise RuntimeError(f"No m2_s2_*.json run records found in {runs_dir}")
    return records


def _get_s90(rec: Dict[str, Any]) -> Optional[int]:
    fm = rec.get("final_metrics", {})
    if fm.get("steps_to_90pct_best_val_acc") is not None:
        return int(fm["steps_to_90pct_best_val_acc"])
    return compute_steps_to_90pct_best_val_acc(rec.get("history", []))


def generate_step2_report(
    runs_dir: Path = Path("results/runs"),
    tables_dir: Path = Path("results/tables"),
    figures_dir: Path = Path("results/figures"),
) -> Dict[str, Any]:
    """Generate Table 2.2 (CSV + MD) and Figure 2 (PNG) strictly from m2_s2_*.json logs."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_runs = _load_step2_runs(runs_dir)

    # Separate seed-42 sweep runs from extra confirmation seeds
    sweep_runs = [r for r in all_runs if int(r.get("seed", 0)) == LOCKED_SWEEP_SEED]
    if not sweep_runs:
        sweep_runs = list(all_runs)

    # Group sweep runs by optimiser and sort by LR ascending
    by_opt: Dict[str, List[Dict[str, Any]]] = {opt: [] for opt in OPTIMISER_ORDER}
    for r in sweep_runs:
        opt = str(r["config"]["optimizer"])
        if opt in by_opt:
            by_opt[opt].append(r)
    for opt in OPTIMISER_ORDER:
        by_opt[opt].sort(key=lambda r: float(r["config"]["lr"]))

    # Find each optimiser's best completed run on seed 42 (by VAL Macro-F1, tie-break VAL Acc)
    best_per_opt: Dict[str, Dict[str, Any]] = {}
    for opt in OPTIMISER_ORDER:
        completed = [
            r
            for r in by_opt[opt]
            if r.get("status") == "completed"
            and r.get("final_metrics", {}).get("best_val_macro_f1") is not None
        ]
        if completed:
            best_per_opt[opt] = max(
                completed,
                key=lambda r: (
                    float(r["final_metrics"]["best_val_macro_f1"]),
                    float(r["final_metrics"].get("best_val_acc") or 0.0),
                ),
            )

    if not best_per_opt:
        raise RuntimeError("No completed sweep runs found across any optimiser.")

    # Overall winning (optimiser, lr) from the 15-run sweep
    overall_sweep_winner = max(
        best_per_opt.values(),
        key=lambda r: (
            float(r["final_metrics"]["best_val_macro_f1"]),
            float(r["final_metrics"].get("best_val_acc") or 0.0),
        ),
    )
    win_opt = str(overall_sweep_winner["config"]["optimizer"])
    win_lr_tag = str(overall_sweep_winner["config"]["lr_tag"])
    win_lr = float(overall_sweep_winner["config"]["lr"])

    # Gather all seeds for the winning (optimiser, lr)
    winner_seed_runs = sorted(
        [
            r
            for r in all_runs
            if str(r["config"]["optimizer"]) == win_opt
            and abs(float(r["config"]["lr"]) - win_lr) < 1e-12
            and r.get("status") == "completed"
        ],
        key=lambda r: int(r["seed"]),
    )

    seed_val_f1s = [float(r["final_metrics"]["best_val_macro_f1"]) for r in winner_seed_runs]
    seed_val_accs = [float(r["final_metrics"]["best_val_acc"]) for r in winner_seed_runs]
    seed_s90s = [float(_get_s90(r)) for r in winner_seed_runs if _get_s90(r) is not None]
    seed_times = [float(r["training_time_sec"]) for r in winner_seed_runs]
    seed_vrams = [float(r["peak_vram_mb"]) for r in winner_seed_runs]

    f1_mean, f1_std = _mean_std(seed_val_f1s)
    acc_mean, acc_std = _mean_std(seed_val_accs)
    s90_mean, s90_std = _mean_std(seed_s90s) if seed_s90s else (0.0, 0.0)
    time_mean, time_std = _mean_std(seed_times)
    vram_mean = statistics.mean(seed_vrams) if seed_vrams else 0.0

    # Locate the single seed run evaluated on TEST (or highest VAL F1 among winner seeds)
    tested_runs = [
        r for r in winner_seed_runs if r.get("final_metrics", {}).get("test_macro_f1") is not None
    ]
    if tested_runs:
        single_best_seed_run = tested_runs[0]
    else:
        single_best_seed_run = max(
            winner_seed_runs,
            key=lambda r: (
                float(r["final_metrics"]["best_val_macro_f1"]),
                float(r["final_metrics"].get("best_val_acc") or 0.0),
            ),
        )

    # -----------------------------------------------------------------------
    # Build Table 2.2 rows (CSV + Markdown)
    # -----------------------------------------------------------------------
    csv_fields = [
        "row_type",
        "run_id",
        "optimiser",
        "library_defaults",
        "lr",
        "seed",
        "status",
        "best_step",
        "steps_executed",
        "val_acc_pct",
        "val_macro_f1_pct",
        "steps_to_90pct_best_val_acc",
        "train_time_sec",
        "peak_vram_mb",
        "gpu",
        "test_acc_pct",
        "test_macro_f1_pct",
        "notes",
    ]
    csv_rows: List[Dict[str, Any]] = []
    md_sweep_lines: List[str] = []

    for opt in OPTIMISER_ORDER:
        opt_label = OPTIMISER_DISPLAY_NAMES.get(opt, opt)
        defaults_str = OPT_DEFAULTS_SHORT.get(opt, "-")
        opt_best_id = best_per_opt[opt]["run_id"] if opt in best_per_opt else None

        for r in by_opt[opt]:
            fm = r.get("final_metrics", {})
            rid = r["run_id"]
            lr_tag = r["config"].get("lr_tag", str(r["config"]["lr"]))
            status = r.get("status", "unknown")
            s90 = _get_s90(r)
            is_opt_best = rid == opt_best_id
            is_overall_setting = (opt == win_opt) and (abs(float(r["config"]["lr"]) - win_lr) < 1e-12)

            note_parts = []
            if is_overall_setting:
                note_parts.append("OVERALL WINNER (3-seed confirmed)")
            elif is_opt_best:
                note_parts.append("Optimiser best")
            if status == "diverged":
                note_parts.append(fm.get("diverged_reason") or "Diverged (NaN/Inf)")
            elif fm.get("early_stopped"):
                note_parts.append(f"Early stop @ {fm.get('steps_executed')}")
            note = "; ".join(note_parts) if note_parts else "-"

            val_acc = fm.get("best_val_acc")
            val_f1 = fm.get("best_val_macro_f1")
            test_acc = fm.get("test_acc")
            test_f1 = fm.get("test_macro_f1")

            csv_rows.append(
                {
                    "row_type": "sweep",
                    "run_id": rid,
                    "optimiser": opt_label,
                    "library_defaults": defaults_str,
                    "lr": lr_tag,
                    "seed": int(r["seed"]),
                    "status": status,
                    "best_step": fm.get("best_step", ""),
                    "steps_executed": fm.get("steps_executed", ""),
                    "val_acc_pct": _fmt_pct(val_acc),
                    "val_macro_f1_pct": _fmt_pct(val_f1),
                    "steps_to_90pct_best_val_acc": _fmt_int(s90),
                    "train_time_sec": _fmt_float(r.get("training_time_sec"), 1),
                    "peak_vram_mb": _fmt_float(r.get("peak_vram_mb"), 1),
                    "gpu": r.get("gpu", "unknown"),
                    "test_acc_pct": _fmt_pct(test_acc),
                    "test_macro_f1_pct": _fmt_pct(test_f1),
                    "notes": note,
                }
            )

            opt_md = f"**{opt_label}**" if is_overall_setting else opt_label
            lr_md = f"**`{lr_tag}`**" if is_overall_setting else f"`{lr_tag}`"
            f1_md = f"**{_fmt_pct(val_f1)}**" if is_opt_best else _fmt_pct(val_f1)
            acc_md = f"**{_fmt_pct(val_acc)}**" if is_opt_best else _fmt_pct(val_acc)
            steps_str = f"{fm.get('best_step', '-')}/{fm.get('steps_executed', '-')}"
            md_sweep_lines.append(
                f"| {opt_md} | {lr_md} | {status} | {steps_str} | {acc_md} | {f1_md} | "
                f"{_fmt_int(s90)} | {_fmt_float(r.get('training_time_sec'), 1)} | "
                f"{_fmt_float(r.get('peak_vram_mb'), 1)} | {_fmt_pct(test_acc)} | "
                f"{_fmt_pct(test_f1)} | {note} |"
            )

    # Append extra confirmation seed rows + 3-seed summary row to CSV
    for r in winner_seed_runs:
        if int(r["seed"]) == LOCKED_SWEEP_SEED:
            continue
        fm = r.get("final_metrics", {})
        s90 = _get_s90(r)
        is_best_seed = r["run_id"] == single_best_seed_run["run_id"]
        csv_rows.append(
            {
                "row_type": "confirm_seed",
                "run_id": r["run_id"],
                "optimiser": OPTIMISER_DISPLAY_NAMES.get(win_opt, win_opt),
                "library_defaults": OPT_DEFAULTS_SHORT.get(win_opt, "-"),
                "lr": win_lr_tag,
                "seed": int(r["seed"]),
                "status": r.get("status", "completed"),
                "best_step": fm.get("best_step", ""),
                "steps_executed": fm.get("steps_executed", ""),
                "val_acc_pct": _fmt_pct(fm.get("best_val_acc")),
                "val_macro_f1_pct": _fmt_pct(fm.get("best_val_macro_f1")),
                "steps_to_90pct_best_val_acc": _fmt_int(s90),
                "train_time_sec": _fmt_float(r.get("training_time_sec"), 1),
                "peak_vram_mb": _fmt_float(r.get("peak_vram_mb"), 1),
                "gpu": r.get("gpu", "unknown"),
                "test_acc_pct": _fmt_pct(fm.get("test_acc")),
                "test_macro_f1_pct": _fmt_pct(fm.get("test_macro_f1")),
                "notes": "Winning seed (TEST evaluated once)" if is_best_seed else "3-seed confirmation",
            }
        )

    best_fm = single_best_seed_run.get("final_metrics", {})
    csv_rows.append(
        {
            "row_type": "winner_3seed_summary",
            "run_id": f"m2_s2_{win_opt}_lr{win_lr_tag}_3seed",
            "optimiser": OPTIMISER_DISPLAY_NAMES.get(win_opt, win_opt),
            "library_defaults": OPT_DEFAULTS_SHORT.get(win_opt, "-"),
            "lr": win_lr_tag,
            "seed": "/".join(str(int(r["seed"])) for r in winner_seed_runs),
            "status": "summary",
            "best_step": "",
            "steps_executed": "",
            "val_acc_pct": f"{acc_mean*100:.2f} ± {acc_std*100:.2f}",
            "val_macro_f1_pct": f"{f1_mean*100:.2f} ± {f1_std*100:.2f}",
            "steps_to_90pct_best_val_acc": f"{s90_mean:.0f} ± {s90_std:.0f}",
            "train_time_sec": f"{time_mean:.1f} ± {time_std:.1f}",
            "peak_vram_mb": f"{vram_mean:.1f}",
            "gpu": single_best_seed_run.get("gpu", "unknown"),
            "test_acc_pct": _fmt_pct(best_fm.get("test_acc")),
            "test_macro_f1_pct": _fmt_pct(best_fm.get("test_macro_f1")),
            "notes": f"3-seed mean ± SD; TEST from single best seed ({single_best_seed_run['run_id']})",
        }
    )

    csv_path = tables_dir / "table_2_2_optimisers.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write Markdown Table 2.2
    gpus_used = sorted({str(r.get("gpu", "unknown")) for r in all_runs})
    md_lines = [
        "# Table 2.2: Milestone 2 Step 2 — Controlled Five-Optimiser Sweep on SmallResNet (From Scratch)",
        "",
        "| Optimiser | LR | Status | Best / Exec Steps | VAL Acc (%) | VAL Macro-F1 (%) | Steps to 90% Best VAL Acc | Train Time (s) | Peak VRAM (MB) | TEST Acc (%) | TEST Macro-F1 (%) | Notes |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *md_sweep_lines,
        "",
        f"## 3-Seed Confirmation of Overall Best Setting: `{OPTIMISER_DISPLAY_NAMES.get(win_opt, win_opt)}` @ `lr = {win_lr_tag}`",
        "",
        "| Run ID | Seed | Best / Exec Steps | VAL Acc (%) | VAL Macro-F1 (%) | Steps to 90% Best VAL Acc | Train Time (s) | Peak VRAM (MB) | TEST Acc (%) | TEST Macro-F1 (%) | Notes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in winner_seed_runs:
        fm = r.get("final_metrics", {})
        s90 = _get_s90(r)
        is_best = r["run_id"] == single_best_seed_run["run_id"]
        note = "**Winning seed (evaluated ONCE on TEST)**" if is_best else "3-seed confirmation"
        steps_str = f"{fm.get('best_step', '-')}/{fm.get('steps_executed', '-')}"
        md_lines.append(
            f"| `{r['run_id']}` | {int(r['seed'])} | {steps_str} | {_fmt_pct(fm.get('best_val_acc'))} | "
            f"{_fmt_pct(fm.get('best_val_macro_f1'))} | {_fmt_int(s90)} | "
            f"{_fmt_float(r.get('training_time_sec'), 1)} | {_fmt_float(r.get('peak_vram_mb'), 1)} | "
            f"{_fmt_pct(fm.get('test_acc'))} | {_fmt_pct(fm.get('test_macro_f1'))} | {note} |"
        )

    md_lines.append(
        f"| **3-Seed Mean ± SD** | `{len(winner_seed_runs)} seeds` | - | "
        f"**{acc_mean*100:.2f} ± {acc_std*100:.2f}** | **{f1_mean*100:.2f} ± {f1_std*100:.2f}** | "
        f"**{s90_mean:.0f} ± {s90_std:.0f}** | {time_mean:.1f} ± {time_std:.1f} | {vram_mean:.1f} | "
        f"**{_fmt_pct(best_fm.get('test_acc'))}** | **{ _fmt_pct(best_fm.get('test_macro_f1'))}** | "
        f"TEST from `{single_best_seed_run['run_id']}` only |"
    )

    md_lines.extend(
        [
            "",
            "### Logged PyTorch Library Defaults & Controlled Protocol",
            "- **Locked Architecture:** `SmallResNet(num_classes=10, dropout=0.2)` (`2,797,610` params, random Kaiming init, zero pretrained weights) — Amr's Step 1 winner.",
            "- **Locked Training Contract:** `dataset_64x64.npz` (100% labels, TRAIN-only z-score `configs/norm_stats.json`), `RandomCrop(64, pad=4, reflect) + RandomHorizontalFlip(0.5)`, `batch_size=128`, `max_steps=3000`, `eval_every_steps=100`, `early_stop_patience=5` on VAL Macro-F1, linear warmup (`150` steps) + cosine decay (`min_lr_ratio=1e-3`), `grad_clip_norm=1.0`.",
            f"- **Hardware:** `{', '.join(gpus_used)}` (identical GPU across all runs)." if len(gpus_used) == 1 else f"- **Hardware:** Mixed GPUs (`{', '.join(gpus_used)}`).",
            "- **Logged Optimiser Defaults:**",
        ]
    )
    for opt in OPTIMISER_ORDER:
        md_lines.append(f"  - **{OPTIMISER_DISPLAY_NAMES[opt]}:** `{OPT_DEFAULTS_SHORT[opt]}`")
    md_lines.append(
        f"- **Winning Checkpoint SHA-256:** `{best_fm.get('checkpoint_sha256', '-')}` (`{best_fm.get('best_checkpoint', '-')}`)"
    )

    md_path = tables_dir / "table_2_2_optimisers.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # -----------------------------------------------------------------------
    # Generate Figure 2 (results/figures/fig2_m2_optimisers.png)
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=200)

    # --- Panel (a): VAL Accuracy vs. Learning Rate (log x-axis) ---
    min_valid_acc = 100.0
    diverged_pts: List[Tuple[str, float]] = []

    for opt in OPTIMISER_ORDER:
        lrs_ok: List[float] = []
        accs_ok: List[float] = []
        for r in by_opt[opt]:
            lr_val = float(r["config"]["lr"])
            fm = r.get("final_metrics", {})
            if r.get("status") == "completed" and fm.get("best_val_acc") is not None:
                acc_pct = float(fm["best_val_acc"]) * 100.0
                lrs_ok.append(lr_val)
                accs_ok.append(acc_pct)
                min_valid_acc = min(min_valid_acc, acc_pct)
            else:
                diverged_pts.append((opt, lr_val))

        if lrs_ok:
            label = OPTIMISER_DISPLAY_NAMES[opt]
            lw = 2.6 if opt == win_opt else 1.9
            ms = 8.0 if opt == win_opt else 6.5
            ax1.plot(
                lrs_ok,
                accs_ok,
                marker=OPT_MARKERS[opt],
                color=OPT_COLORS[opt],
                linewidth=lw,
                markersize=ms,
                label=label,
                zorder=4 if opt == win_opt else 3,
            )
            # Annotate each optimiser's peak accuracy with non-overlapping offsets
            best_i = int(np.argmax(accs_ok))
            offset_map = {
                "sgd_nesterov": (0, 8),
                "rmsprop": (-4, -15),
                "adam": (14, -14),
                "nadam": (-10, 9),
                "adamw": (10, 9),
            }
            dx, dy = offset_map.get(opt, (0, 8))
            ax1.annotate(
                f"{accs_ok[best_i]:.1f}%",
                xy=(lrs_ok[best_i], accs_ok[best_i]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=8.0,
                fontweight="bold" if opt == win_opt else "normal",
                color=OPT_COLORS[opt],
            )

    y_low_a = max(0.0, math.floor((min_valid_acc - 6.0) / 5.0) * 5.0)
    y_high_a = min(100.0, max(95.0, STEP1_REF_VAL_ACC_PCT + 4.5))

    if diverged_pts:
        div_y = y_low_a + 1.5
        for idx_d, (opt, lr_val) in enumerate(diverged_pts):
            ax1.scatter(
                [lr_val],
                [div_y],
                marker="X",
                s=95,
                color=OPT_COLORS[opt],
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
                label="Diverged (NaN/Inf)" if idx_d == 0 else None,
            )

    ax1.axhline(
        STEP1_REF_VAL_ACC_PCT,
        color="#4a5568",
        linestyle=":",
        linewidth=1.3,
        label=f"Step 1 SmallResNet ref ({STEP1_REF_VAL_ACC_PCT:.2f}%)",
    )
    ax1.set_xscale("log")
    ax1.set_ylim(y_low_a, y_high_a)
    ax1.set_title("(a) VAL Accuracy vs. Learning Rate (All 5 Optimisers)", fontweight="bold", fontsize=11)
    ax1.set_xlabel("Learning Rate (log scale)", fontsize=10)
    ax1.set_ylabel("Best VAL Accuracy (%)", fontsize=10)
    ax1.grid(True, which="both", linestyle="--", alpha=0.32)
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92)

    # --- Panel (b): VAL & TRAIN Accuracy Curves vs. Steps (Best LR per Optimiser) ---
    for opt in OPTIMISER_ORDER:
        if opt not in best_per_opt:
            continue
        rec = best_per_opt[opt]
        lr_tag = rec["config"].get("lr_tag", str(rec["config"]["lr"]))
        color = OPT_COLORS[opt]
        marker = OPT_MARKERS[opt]

        if opt == win_opt and len(winner_seed_runs) > 1:
            # Plot 3-seed min-max spread band across every step with >= 2 active seeds,
            # AND plot the winning seed's full trajectory all the way to its final step.
            all_steps = sorted({int(h["step"]) for r in winner_seed_runs for h in r.get("history", [])})
            band_steps: List[int] = []
            band_min: List[float] = []
            band_max: List[float] = []
            for s in all_steps:
                vals_at_s = [
                    float(h["val_acc"]) * 100.0
                    for r in winner_seed_runs
                    for h in r.get("history", [])
                    if int(h["step"]) == s
                ]
                if len(vals_at_s) >= 2:
                    band_steps.append(s)
                    band_min.append(min(vals_at_s))
                    band_max.append(max(vals_at_s))

            if band_steps:
                ax2.fill_between(
                    band_steps,
                    band_min,
                    band_max,
                    color=color,
                    alpha=0.18,
                    label=f"{OPTIMISER_DISPLAY_NAMES[opt]} 3-seed band (seeds 42/123/456)",
                    zorder=2,
                )

            win_hist = single_best_seed_run.get("history", [])
            win_steps = [int(h["step"]) for h in win_hist]
            win_vals = [float(h["val_acc"]) * 100.0 for h in win_hist]
            s90_w = _get_s90(single_best_seed_run)
            lbl = (
                f"{OPTIMISER_DISPLAY_NAMES[opt]} (lr={lr_tag}, best seed; "
                f"90% @ {s90_w} steps)"
            )
            ax2.plot(win_steps, win_vals, color=color, linewidth=2.6, label=lbl, zorder=4)

            if all("train_acc" in h for h in win_hist):
                win_tr = [float(h["train_acc"]) * 100.0 for h in win_hist]
                ax2.plot(win_steps, win_tr, color=color, linestyle="--", linewidth=1.0, alpha=0.35, zorder=1)

            if s90_w is not None:
                match = [h for h in win_hist if int(h["step"]) == s90_w]
                if match:
                    ax2.scatter(
                        [s90_w],
                        [float(match[0]["val_acc"]) * 100.0],
                        marker="*",
                        s=185,
                        color=color,
                        edgecolors="black",
                        linewidths=0.9,
                        zorder=6,
                    )
            continue

        hist = rec.get("history", [])
        if not hist:
            continue
        steps = [int(h["step"]) for h in hist]
        val_accs = [float(h["val_acc"]) * 100.0 for h in hist]
        s90 = _get_s90(rec)
        s90_txt = f"90% @ {s90} steps" if s90 is not None else "90% N/A"
        lbl = f"{OPTIMISER_DISPLAY_NAMES[opt]} (lr={lr_tag}; {s90_txt})"

        ax2.plot(steps, val_accs, color=color, linewidth=1.9, label=lbl, zorder=3)
        if all("train_acc" in h for h in hist):
            tr_accs = [float(h["train_acc"]) * 100.0 for h in hist]
            ax2.plot(steps, tr_accs, color=color, linestyle="--", linewidth=0.9, alpha=0.28, zorder=1)

        if s90 is not None:
            match = [h for h in hist if int(h["step"]) == s90]
            if match:
                ax2.scatter(
                    [s90],
                    [float(match[0]["val_acc"]) * 100.0],
                    marker=marker,
                    s=85,
                    color=color,
                    edgecolors="black",
                    linewidths=0.9,
                    zorder=5,
                )

    # Subtle legend entry explaining faint dashed train curves & 90% markers
    ax2.plot([], [], color="#555555", linestyle="--", linewidth=1.0, alpha=0.5, label="Faint dashed: TRAIN acc")
    ax2.scatter([], [], marker="*", s=110, color="#333333", label="Marker: step to 90% own best VAL acc")

    ax2.set_title("(b) VAL & TRAIN Accuracy vs. Steps (Best LR per Optimiser)", fontweight="bold", fontsize=11)
    ax2.set_xlabel("Optimiser Step", fontsize=10)
    ax2.set_ylabel("Accuracy (%)", fontsize=10)
    ax2.set_ylim(20, 102)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Milestone 2 Step 2: Five Optimisers Study on SmallResNet (From Scratch, 64×64)",
        fontweight="bold",
        fontsize=12.5,
    )
    fig.tight_layout()
    fig_path = figures_dir / "fig2_m2_optimisers.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved Table 2.2 CSV -> {csv_path}")
    print(f"Saved Table 2.2 MD  -> {md_path}")
    print(f"Saved Figure 2 PNG  -> {fig_path}")

    return {
        "winner_optimizer": win_opt,
        "winner_lr": win_lr,
        "winner_lr_tag": win_lr_tag,
        "winner_best_seed_run_id": single_best_seed_run["run_id"],
        "three_seed_val_f1_mean": round(f1_mean, 4),
        "three_seed_val_f1_std": round(f1_std, 4),
        "three_seed_val_acc_mean": round(acc_mean, 4),
        "three_seed_val_acc_std": round(acc_std, 4),
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "fig_path": str(fig_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Milestone 2 Step 2 Table 2.2 and Figure 2 from results/runs/m2_s2_*.json."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    generate_step2_report(
        runs_dir=args.runs_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    main()
