"""Milestone 2 Step 1 analysis: audit trials, select winner by VAL Macro-F1, evaluate TEST once,
generate Table 2.1 + Figure 1 (curves + 3 block diagrams), and print the Steps 2-5 handoff block.

Usage:
    python -m src.analyze_m2_step1 --data /content/dataset_64x64.npz --ckpt-dir /content/drive/MyDrive/ci_project/checkpoints
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import torch

from src.train_m2_classifier import evaluate_m2_checkpoint
from src.utils.tracking import compute_sha256

ARCH_ORDER = ["small_resnet", "small_mobilenetv2", "small_vit"]
ARCH_LABELS = {
    "small_resnet": "SmallResNet (Residual CNN)",
    "small_mobilenetv2": "SmallMobileNetV2 (Efficient MBConv)",
    "small_vit": "SmallViT (8x8 Patch ViT)",
}
ARCH_COLORS = {
    "small_resnet": "#2b6cb0",
    "small_mobilenetv2": "#2f855a",
    "small_vit": "#b7791f",
}


def draw_block_diagram(ax, title: str, subtitle: str, blocks: list, accent: str, skip_note: str) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.2, 0.2), 9.6, 9.5,
        boxstyle="round,pad=0.15,rounding_size=0.35",
        linewidth=1.5, edgecolor=accent, facecolor="#f8fafc",
    )
    ax.add_patch(card)

    ax.text(5.0, 9.25, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=accent)
    ax.text(5.0, 8.70, subtitle, ha="center", va="center", fontsize=8.0, color="#4a5568")

    n = len(blocks)
    y_top = 8.05
    y_bot = 1.15
    step_y = (y_top - y_bot) / max(n - 1, 1)
    box_h = min(0.88, step_y * 0.68)

    for i, (label, shape, fill) in enumerate(blocks):
        yc = y_top - i * step_y
        rect = FancyBboxPatch(
            (0.85, yc - box_h / 2), 8.3, box_h,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            linewidth=1.0, edgecolor="#4a5568", facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(5.0, yc + 0.11, label, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1a202c")
        ax.text(5.0, yc - 0.17, shape, ha="center", va="center", fontsize=7.2, color="#2d3748")
        if i < n - 1:
            y_next_top = (y_top - (i + 1) * step_y) + box_h / 2
            ax.annotate(
                "", xy=(5.0, y_next_top + 0.03), xytext=(5.0, yc - box_h / 2 - 0.03),
                arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=1.1),
            )

    ax.text(5.0, 0.52, skip_note, ha="center", va="center", fontsize=7.3, style="italic", color="#2d3748")


def analyze_step1(
    data_path: Path,
    ckpt_dir: Path,
    config_path: Path = Path("configs/base.yaml"),
    runs_dir: Path = Path("results/runs"),
    tables_dir: Path = Path("results/tables"),
    figures_dir: Path = Path("results/figures"),
    checkpoints_csv: Path = Path("results/checkpoints.csv"),
    device: str | None = None,
) -> Dict[str, Any]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_runs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(runs_dir.glob("m2_s1_*.json"))
    ]
    completed_runs = [r for r in all_runs if r.get("status") == "completed"]
    if not completed_runs:
        raise RuntimeError(f"No completed m2_s1_*.json runs found in {runs_dir}")

    by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ARCH_ORDER}
    for r in completed_runs:
        arch = r["config"]["arch"]
        if arch in by_arch:
            by_arch[arch].append(r)

    for arch in ARCH_ORDER:
        if not by_arch[arch]:
            raise RuntimeError(f"Missing completed trials for architecture '{arch}' in {runs_dir}")
        if len(by_arch[arch]) > 4:
            raise RuntimeError(f"Architecture '{arch}' has {len(by_arch[arch])} trials (max allowed is 4).")
        by_arch[arch].sort(key=lambda x: x["final_metrics"]["best_val_macro_f1"], reverse=True)

    winners = {arch: by_arch[arch][0] for arch in ARCH_ORDER}
    overall_winner_arch = max(ARCH_ORDER, key=lambda a: winners[a]["final_metrics"]["best_val_macro_f1"])
    overall_winner = winners[overall_winner_arch]

    devices_used = sorted({r.get("gpu", "unknown") for r in completed_runs})
    mixed_hw = len(devices_used) > 1
    hw_caveat = (
        f"Mixed hardware across trials ({', '.join(devices_used)}); wall-clock times reflect each run's logged GPU."
        if mixed_hw
        else f"All Step 1 trials trained on {devices_used[0]}."
    )

    print("=== Milestone 2 Step 1 Family Winners (VAL Macro-F1 selection) ===")
    for arch in ARCH_ORDER:
        r = winners[arch]
        fm = r["final_metrics"]
        print(
            f"  {arch:18s}: {r['run_id']:36s} | VAL F1={fm['best_val_macro_f1']*100:.2f}% | "
            f"VAL Acc={fm['best_val_acc']*100:.2f}% | GPU={r.get('gpu')}"
        )
    print(f"\n>>> OVERALL STEP 1 WINNER: {overall_winner_arch} ({overall_winner['run_id']}) <<<\n")

    # ONE-TIME TEST evaluation per family winner (skip if already evaluated and logged)
    device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
    test_results: Dict[str, Dict[str, float]] = {}
    for arch in ARCH_ORDER:
        r = winners[arch]
        rid = r["run_id"]
        fm = r["final_metrics"]
        if "test_macro_f1" in fm and "test_acc" in fm:
            test_results[arch] = {
                "macro_f1": float(fm["test_macro_f1"]),
                "acc": float(fm["test_acc"]),
                "loss": float(fm.get("test_loss", 0.0)),
                "inference_ms_per_img": float(fm.get("inference_ms_per_img", 0.0)),
            }
            print(
                f"[TEST CACHED] {rid:36s} | TEST Macro-F1={fm['test_macro_f1']*100:.2f}% | "
                f"TEST Acc={fm['test_acc']*100:.2f}%"
            )
            continue

        ckpt_path = ckpt_dir / rid / "best_ckpt.pt"
        if not ckpt_path.is_file():
            fallback = Path("checkpoints") / rid / "best_ckpt.pt"
            if fallback.is_file():
                ckpt_path = fallback
            else:
                raise FileNotFoundError(
                    f"Missing winning checkpoint for {rid}: checked {ckpt_path} and {fallback}. "
                    f"Ensure {rid}/best_ckpt.pt is uploaded to Google Drive ci_project/checkpoints/."
                )

        # Verify SHA-256 matches logged hash before running single-use TEST evaluation
        expected_sha = fm.get("checkpoint_sha256")
        if expected_sha:
            actual_sha = compute_sha256(ckpt_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {ckpt_path}: expected {expected_sha}, got {actual_sha}"
                )
            print(f"[SHA-256 OK]  {rid}: {actual_sha[:16]}...")

        tr = evaluate_m2_checkpoint(
            ckpt_path=ckpt_path,
            config_path=config_path,
            data_path=data_path,
            split="test",
            device=device_str,
        )
        test_results[arch] = tr
        print(
            f"[TEST ONCE]   {rid:36s} | TEST Macro-F1={tr['macro_f1']*100:.2f}% | "
            f"TEST Acc={tr['acc']*100:.2f}% | {tr['inference_ms_per_img']:.4f} ms/img"
        )

        run_path = runs_dir / f"{rid}.json"
        record = json.loads(run_path.read_text(encoding="utf-8"))
        record["final_metrics"]["test_macro_f1"] = round(tr["macro_f1"], 4)
        record["final_metrics"]["test_acc"] = round(tr["acc"], 4)
        record["final_metrics"]["test_loss"] = round(tr["loss"], 6)
        record["final_metrics"]["inference_ms_per_img"] = tr["inference_ms_per_img"]
        record["final_metrics"]["is_family_winner"] = True
        record["final_metrics"]["is_step1_overall_winner"] = arch == overall_winner_arch
        run_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    # Complete trial log table (table_2_1_trials.{csv,md})
    trial_rows = []
    for r in completed_runs:
        c = r["config"]
        fm = r["final_metrics"]
        rid = r["run_id"]
        arch = c["arch"]
        is_win = rid == winners[arch]["run_id"]
        tr = test_results[arch] if is_win else None
        trial_rows.append({
            "run_id": rid,
            "arch": arch,
            "lr": c["lr"],
            "weight_decay": c["weight_decay"],
            "dropout": c["dropout"],
            "total_params": fm["total_params"],
            "best_step": fm["best_step"],
            "steps_executed": fm["steps_executed"],
            "val_macro_f1_pct": round(fm["best_val_macro_f1"] * 100, 2),
            "val_acc_pct": round(fm["best_val_acc"] * 100, 2),
            "test_macro_f1_pct": round(tr["macro_f1"] * 100, 2) if tr else "",
            "test_acc_pct": round(tr["acc"] * 100, 2) if tr else "",
            "train_time_sec": r["training_time_sec"],
            "peak_vram_mb": r["peak_vram_mb"],
            "device": r.get("gpu", "unknown"),
            "selected": "winner" if rid == overall_winner["run_id"] else ("family_best" if is_win else ""),
        })

    with open(tables_dir / "table_2_1_trials.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        w.writeheader()
        w.writerows(trial_rows)

    md_trials = [
        "# Table 2.1-Trials: Milestone 2 Step 1 Complete Trial Log (<= 4 Trials per Family, 100% Labels)\n",
        "| Run ID | Arch | LR | WD | Drop | Params | Best Step | VAL F1 (%) | VAL Acc (%) | TEST F1 (%) | TEST Acc (%) | Time (s) | Peak VRAM (MB) | Device | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in trial_rows:
        md_trials.append(
            f"| `{row['run_id']}` | {row['arch']} | {row['lr']} | {row['weight_decay']} | {row['dropout']} | "
            f"{row['total_params']:,} | {row['best_step']}/{row['steps_executed']} | "
            f"{row['val_macro_f1_pct']:.2f} | {row['val_acc_pct']:.2f} | "
            f"{row['test_macro_f1_pct'] if row['test_macro_f1_pct'] != '' else '-'} | "
            f"{row['test_acc_pct'] if row['test_acc_pct'] != '' else '-'} | "
            f"{row['train_time_sec']:.1f} | {row['peak_vram_mb']:.1f} | {row['device']} | {row['selected'] or '-'} |"
        )
    (tables_dir / "table_2_1_trials.md").write_text("\n".join(md_trials) + "\n", encoding="utf-8")

    # Table 2.1: 3 new scratch classifiers + M1 C2, C3, C4 (TEST only)
    m1_rows = list(csv.DictReader(open(tables_dir / "table_1_3.csv", encoding="utf-8")))
    m1_by_id = {r["winning_run_id"]: r for r in m1_rows}

    table_2_1_rows = []
    for arch in ARCH_ORDER:
        r = winners[arch]
        fm = r["final_metrics"]
        tr = test_results[arch]
        is_overall = arch == overall_winner_arch
        note = (
            "M2 Step 1 WINNER (by VAL Macro-F1; handed off to Steps 2 & 5)"
            if is_overall
            else "M2 Step 1 scratch family best (VAL selection)"
        )
        table_2_1_rows.append({
            "classifier": f"M2 Step 1: {ARCH_LABELS[arch]}",
            "winning_run_id": r["run_id"],
            "total_params": fm["total_params"],
            "scaling": "TRAIN norm_stats.json (z-score)",
            "val_top1_acc_pct": f"{fm['best_val_acc']*100:.2f}",
            "val_macro_f1_pct": f"{fm['best_val_macro_f1']*100:.2f}",
            "test_top1_acc_pct": f"{tr['acc']*100:.2f}",
            "test_macro_f1_pct": f"{tr['macro_f1']*100:.2f}",
            "train_time_sec": f"{r['training_time_sec']:.1f}",
            "peak_gpu_mb": f"{r['peak_vram_mb']:.1f}",
            "inference_ms_per_img": f"{tr['inference_ms_per_img']:.4f}",
            "device": r.get("gpu", "unknown"),
            "notes": note,
        })

    for ref_id, pretty_name, ref_scale, ref_gpu, ref_note in [
        ("c2_ft_100_lr1e-3_m1.0_wd1e-4", "M1 Ref: Fine-Tuned AE Encoder (C2)", "[0, 1]", "Quadro T1000", "M1 pre-trained AE encoder fine-tuned (100% labels)"),
        ("c3_sup_100_lr3e-4_wd1e-2", "M1 Ref: Supervised Baseline CNN (C3)", "[0, 1]", "M1 GPU", "M1 3-conv ConvEncoder trained from scratch (100% labels)"),
        ("c4_resnet18_100_224_lr1e-4_wd1e-2", "M1 Ref: Pretrained ResNet-18 (C4)", "ImageNet norm (224x224)", "M1 GPU", "ImageNet-1k pretrained; VAL leaked — compare TEST only"),
    ]:
        ref = m1_by_id[ref_id]
        is_c4 = ref_id.startswith("c4_")
        table_2_1_rows.append({
            "classifier": pretty_name,
            "winning_run_id": ref_id,
            "total_params": int(ref["total_params"]),
            "scaling": ref_scale,
            "val_top1_acc_pct": "N/A (leaked)" if is_c4 else ref["val_top1_acc_pct"],
            "val_macro_f1_pct": "N/A (leaked)" if is_c4 else ref["val_macro_f1_pct"],
            "test_top1_acc_pct": ref["test_top1_acc_pct"],
            "test_macro_f1_pct": ref["test_macro_f1_pct"],
            "train_time_sec": ref["train_time_sec"],
            "peak_gpu_mb": ref["peak_gpu_mb"],
            "inference_ms_per_img": ref["inference_ms_per_img"],
            "device": ref_gpu,
            "notes": ref_note,
        })

    with open(tables_dir / "table_2_1_classifiers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table_2_1_rows[0].keys()))
        w.writeheader()
        w.writerows(table_2_1_rows)

    md_t21 = [
        "# Table 2.1: Milestone 2 Step 1 Classifiers from Scratch vs. Milestone 1 Baselines (100% Labels)\n",
        "| Classifier | Winning Run ID | Params | Scaling | VAL Acc (%) | VAL Macro-F1 (%) | TEST Acc (%) | TEST Macro-F1 (%) | Train Time (s) | Peak VRAM (MB) | Device | Notes |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in table_2_1_rows:
        md_t21.append(
            f"| {row['classifier']} | `{row['winning_run_id']}` | {row['total_params']:,} | {row['scaling']} | "
            f"{row['val_top1_acc_pct']} | {row['val_macro_f1_pct']} | {row['test_top1_acc_pct']} | "
            f"{row['test_macro_f1_pct']} | {row['train_time_sec']} | {row['peak_gpu_mb']} | "
            f"{row['device']} | {row['notes']} |"
        )
    md_t21.append(
        "\n- All 3 Milestone 2 Step 1 classifiers initialized from random weights (zero pretrained weights), trained on 64×64 RGB images normalized with TRAIN-only `configs/norm_stats.json` (`normalize=True`), M1 augmentations (`RandomCrop(64, pad=4, reflect)` + `RandomHorizontalFlip(0.5)`), `batch_size=128`, `max_steps=3000`, `patience=5` on `VAL Macro-F1`, `<=4` trials per family."
    )
    md_t21.append(f"- Hardware note: {hw_caveat}")
    md_t21.append(
        "- Winner selected strictly on `VAL Macro-F1`; each family's best checkpoint was evaluated **once** on `TEST`. M1 Pretrained ResNet-18 (`C4`) is compared on `TEST` only due to ImageNet-1k VAL overlap."
    )
    (tables_dir / "table_2_1_classifiers.md").write_text("\n".join(md_t21) + "\n", encoding="utf-8")

    # Structured summary JSON
    summary = {
        "milestone": 2,
        "step": "step1_classifiers",
        "member": "Amr Hisham Nagy (2300355)",
        "hardware_note": hw_caveat,
        "overall_winner_arch": overall_winner_arch,
        "overall_winner_run_id": overall_winner["run_id"],
        "overall_winner_model_kwargs": overall_winner["config"]["model_kwargs"],
        "input_contract": {
            "normalize": True,
            "norm_stats_path": "configs/norm_stats.json",
            "augment_train": "RandomCrop(64, padding=4, padding_mode='reflect') + RandomHorizontalFlip(p=0.5)",
            "batch_size": 128,
            "max_steps": 3000,
            "eval_every_steps": 100,
            "early_stop_patience": 5,
        },
        "family_winners": {
            a: {
                "run_id": winners[a]["run_id"],
                "model_kwargs": winners[a]["config"]["model_kwargs"],
                "val_macro_f1": winners[a]["final_metrics"]["best_val_macro_f1"],
                "val_acc": winners[a]["final_metrics"]["best_val_acc"],
                "test_macro_f1": round(test_results[a]["macro_f1"], 4),
                "test_acc": round(test_results[a]["acc"], 4),
                "total_params": winners[a]["final_metrics"]["total_params"],
                "device": winners[a].get("gpu", "unknown"),
                "checkpoint_sha256": winners[a]["final_metrics"]["checkpoint_sha256"],
            }
            for a in ARCH_ORDER
        },
    }
    Path("results/m2_step1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Figure 1: Training/VAL curves + 3 clean architectural block diagrams
    fig = plt.figure(figsize=(16.5, 9.8))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.05, 1.25], hspace=0.28, wspace=0.22)

    ax_loss = fig.add_subplot(gs[0, 0:3])
    for arch in ARCH_ORDER:
        r = winners[arch]
        steps = [h["step"] for h in r["history"]]
        tloss = [h["train_loss"] for h in r["history"]]
        vloss = [h["val_loss"] for h in r["history"]]
        ax_loss.plot(steps, tloss, lw=2.0, color=ARCH_COLORS[arch], linestyle="-", label=f"{ARCH_LABELS[arch]} (Train)")
        ax_loss.plot(steps, vloss, lw=1.6, color=ARCH_COLORS[arch], linestyle="--", alpha=0.85, label=f"{ARCH_LABELS[arch]} (VAL)")
    ax_loss.set_title("A. Training (solid) vs. VAL (dashed) Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax_loss.set_xlabel("Optimizer Step (batch size = 128, max_steps = 3000)")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(fontsize=7.5, ncol=2, loc="upper right")

    ax_f1 = fig.add_subplot(gs[0, 3:6])
    for arch in ARCH_ORDER:
        r = winners[arch]
        steps = [h["step"] for h in r["history"]]
        vf1 = [h["val_macro_f1"] * 100 for h in r["history"]]
        tf1 = test_results[arch]["macro_f1"] * 100
        best_vf1 = r["final_metrics"]["best_val_macro_f1"] * 100
        ax_f1.plot(
            steps, vf1, marker="o", ms=3, lw=2.1, color=ARCH_COLORS[arch],
            label=f"{ARCH_LABELS[arch]} (VAL {best_vf1:.1f}% / TEST {tf1:.1f}%)",
        )
    ax_f1.axhline(75.77, color="#718096", linestyle=":", lw=1.4, label="M1 Ref: Fine-Tuned AE C2 (VAL 75.8% / TEST 76.7%)")
    ax_f1.axhline(74.88, color="#a0aec0", linestyle="-.", lw=1.4, label="M1 Ref: Supervised Baseline C3 (VAL 74.9% / TEST 77.3%)")
    ax_f1.set_title("B. VAL Macro-F1 (%) Across Steps — Winning Run per Family", fontsize=11, fontweight="bold")
    ax_f1.set_xlabel("Optimizer Step (early stopping patience = 5 on VAL Macro-F1)")
    ax_f1.set_ylabel("VAL Macro-F1 (%)")
    ax_f1.set_ylim(20, 96)
    ax_f1.grid(alpha=0.3)
    ax_f1.legend(fontsize=7.6, loc="lower right")

    ax_b1 = fig.add_subplot(gs[1, 0:2])
    draw_block_diagram(
        ax_b1,
        title="C1. SmallResNet (Residual CNN)",
        subtitle=f"2,797,610 params · ReLU · VAL {winners['small_resnet']['final_metrics']['best_val_macro_f1']*100:.1f}% / TEST {test_results['small_resnet']['macro_f1']*100:.1f}%",
        blocks=[
            ("Input RGB (TRAIN norm_stats.json)", "(B, 3, 64, 64)", "#edf2f7"),
            ("Stem: Conv 3×3 (s=1) + BN + ReLU", "(B, 32, 64, 64)  [no maxpool]", "#bee3f8"),
            ("Stage 1: 2× BasicBlock (32, s=1)", "(B, 32, 64, 64)", "#90cdf4"),
            ("Stage 2: 2× BasicBlock (64, s=2)", "(B, 64, 32, 32)", "#90cdf4"),
            ("Stage 3: 2× BasicBlock (128, s=2)", "(B, 128, 16, 16)", "#63b3ed"),
            ("Stage 4: 2× BasicBlock (256, s=2)", "(B, 256, 8, 8)", "#63b3ed"),
            ("GAP -> Dropout -> Linear(256, 10)", "Logits: (B, 10)", "#ebf8ff"),
        ],
        accent=ARCH_COLORS["small_resnet"],
        skip_note="BasicBlock: [Conv3×3-BN-ReLU-Conv3×3-BN] + Skip (1×1 proj if s=2)",
    )

    ax_b2 = fig.add_subplot(gs[1, 2:4])
    draw_block_diagram(
        ax_b2,
        title="C2. SmallMobileNetV2 (Efficient CNN)",
        subtitle=f"900,298 params (3.1× smaller) · ReLU6 · VAL {winners['small_mobilenetv2']['final_metrics']['best_val_macro_f1']*100:.1f}% / TEST {test_results['small_mobilenetv2']['macro_f1']*100:.1f}%",
        blocks=[
            ("Input RGB (TRAIN norm_stats.json)", "(B, 3, 64, 64)", "#edf2f7"),
            ("Stem: Conv 3×3 (s=1) + BN + ReLU6", "(B, 32, 64, 64)", "#c6f6d5"),
            ("MBConv t=1, c=16 (×1, s=1) -> t=6, c=24 (×2, s=2)", "(B, 24, 32, 32)", "#9ae6b4"),
            ("MBConv t=6, c=32 (×3, s=2) -> c=64 (×3, s=2)", "(B, 64, 8, 8)", "#9ae6b4"),
            ("MBConv t=6, c=96 (×2, s=1) -> c=160 (×2, s=2)", "(B, 160, 4, 4)", "#68d391"),
            ("Head Conv 1×1 (160->320) + BN + ReLU6", "(B, 320, 4, 4)", "#68d391"),
            ("GAP -> Dropout -> Linear(320, 10)", "Logits: (B, 10)", "#f0fff4"),
        ],
        accent=ARCH_COLORS["small_mobilenetv2"],
        skip_note="MBConv: 1×1 Expand -> 3×3 Depthwise -> 1×1 Linear Bottleneck (+Skip)",
    )

    ax_b3 = fig.add_subplot(gs[1, 4:6])
    draw_block_diagram(
        ax_b3,
        title="C3. SmallViT (Vision Transformer)",
        subtitle=f"2,721,226 params · GELU · VAL {winners['small_vit']['final_metrics']['best_val_macro_f1']*100:.1f}% / TEST {test_results['small_vit']['macro_f1']*100:.1f}%",
        blocks=[
            ("Input RGB (TRAIN norm_stats.json)", "(B, 3, 64, 64)", "#edf2f7"),
            ("8×8 Patch Projection (Conv 8×8, s=8)", "(B, 64, 192)  [64 patch tokens]", "#fefcbf"),
            ("Prepend [CLS] + Learnable PosEmbed + Drop", "(B, 65, 192)  [65 tokens total]", "#faf089"),
            ("Pre-LN Encoder ×6: LN -> MHSA (6 heads)", "Residual: x + MHSA(LN(x))", "#f6e05e"),
            ("Pre-LN Encoder ×6: LN -> MLP (192->768->192)", "Residual: x + GELU_MLP(LN(x))", "#f6e05e"),
            ("Extract [CLS] Token -> Final LayerNorm", "(B, 192)", "#ecc94b"),
            ("Dropout -> Linear(192, 10)", "Logits: (B, 10)", "#fffff0"),
        ],
        accent=ARCH_COLORS["small_vit"],
        skip_note="Zero conv inductive bias beyond patchify; matched params to SmallResNet",
    )

    fig.suptitle(
        "Figure 1: Milestone 2 Step 1 — Three From-Scratch 64×64 Classifiers (Curves & Architecture Diagrams)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    fig.savefig(figures_dir / "fig1_classifiers.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Print Handoff Summary for Steps 2-5
    w_fm = overall_winner["final_metrics"]
    print("\n" + "=" * 76)
    print("MILESTONE 2 STEP 1 HANDOFF SUMMARY (AMR HISHAM NAGY -> STEPS 2, 3, 4, 5)")
    print("=" * 76)
    print(f"[Abdullah — Step 2 (feat/m2-step2-optimisers)]")
    print(f"  Winning arch       : {overall_winner_arch}  ({overall_winner['run_id']})")
    print(f"  Import & factory   : from src.models.m2_classifiers import build_m2_classifier")
    print(f"  Constructor kwargs : {overall_winner['config']['model_kwargs']}")
    print(f"  Input scaling      : normalize=True (TRAIN-only configs/norm_stats.json)")
    print(f"  Augmentations      : RandomCrop(64, padding=4, reflect) + RandomHorizontalFlip(p=0.5)")
    print(f"  Budget / EarlyStop : batch_size=128, max_steps=3000, eval_every=100, patience=5 (VAL Macro-F1)")
    print(f"  Baseline to beat   : VAL Macro-F1={w_fm['best_val_macro_f1']*100:.2f}%, VAL Acc={w_fm['best_val_acc']*100:.2f}%")
    print(f"  Best ckpt SHA-256  : {w_fm['checkpoint_sha256']}")
    print(f"  Drive ckpt path    : ci_project/checkpoints/{overall_winner['run_id']}/best_ckpt.pt")
    print(f"\n[Ali / Habib — Step 5 (feat/m2-step5-usefulness)]")
    print(f"  Step 1 run JSONs   : results/runs/m2_s1_*.json ({len(completed_runs)} runs)")
    print(f"  Checkpoints CSV    : {checkpoints_csv}")
    print(f"  Table 2.1 files    : results/tables/table_2_1_classifiers.csv & .md")
    print(f"  Summary JSON       : results/m2_step1_summary.json")
    print(f"\n[Youssef & Khalifa — Steps 3 & 4]")
    print(f"  M1 VAE untouched   : Stay locked to one M1 d=128 VAE checkpoint (vae_run5_beta4, beta=4.0).")
    print("=" * 76)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/dataset_64x64.npz"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    p.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    p.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()
    analyze_step1(
        data_path=args.data,
        ckpt_dir=args.ckpt_dir,
        config_path=args.config,
        runs_dir=args.runs_dir,
        tables_dir=args.tables_dir,
        figures_dir=args.figures_dir,
        checkpoints_csv=args.checkpoints_csv,
        device=args.device,
    )


if __name__ == "__main__":
    main()
