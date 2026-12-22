"""Milestone 2 Final Aggregator (Tables 2.1-2.4, Figure 8, and m2-final Audit) — Habib.

Reads directly from results/runs/*.json (pure Python stdlib + matplotlib Agg for Figure 8)
and enforces all Milestone 2 rules:
  * Table 2.1: 3 scratch classifiers (<=4 trials each, VAL Macro-F1 selection) + M1 C2, C3, C4 (TEST only).
  * Table 2.2: 5-optimiser LR sweep (15 runs + 3-seed winner), computing steps-to-90% of own best VAL acc.
  * Table 2.3: M1 ConvVAE vs. Step 4 VAE-GAN (VAL recon error, train time, 5k FID, cls agreement,
               failed discriminator runs, and automatic lower-FID generator selection).
  * Table 2.4: Step 5 usefulness at 10% labels (Ratio 0 vs. Ratio 1, 3-seed mean +/- sample SD ddof=1)
               with Slide 38 significance check: |mean_1 - mean_0| > max(SD_0, SD_1).
  * Figure 8:  Ratio 0 vs. Ratio 1 accuracy and Macro-F1 with 3-seed individual dots + +/- 1 SD bars.
  * Audit:     Checks Tables 2.1-2.4, Figures 1-8, predictions.md sections, and checkpoints.csv integrity.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.analysis.aggregate_tables import is_significant_3seed, mean_and_sample_sd

ARCH_ORDER = ["small_resnet", "small_mobilenetv2", "small_vit"]
ARCH_LABELS = {
    "small_resnet": "M2 Step 1: SmallResNet (Residual CNN)",
    "small_mobilenetv2": "M2 Step 1: SmallMobileNetV2 (Efficient MBConv)",
    "small_vit": "M2 Step 1: SmallViT (8x8 Patch ViT)",
}
M1_REF_SPECS = [
    ("c2_ft_100_lr1e-3_m1.0_wd1e-4", "M1 Ref: Fine-Tuned AE Encoder (C2)", False),
    ("c3_sup_100_lr3e-4_wd1e-2", "M1 Ref: Supervised Baseline CNN (C3)", False),
    ("c4_resnet18_100_224_lr1e-4_wd1e-2", "M1 Ref: Pretrained ResNet-18 (C4)", True),
]


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100.0:.2f}" if val is not None else ""


def _fmt_num(val: Optional[float], decimals: int = 2) -> str:
    return f"{val:.{decimals}f}" if val is not None else ""


def _write_csv_and_md(
    csv_path: Path,
    md_path: Path,
    headers: List[str],
    rows: List[Dict[str, Any]],
    title: str,
    footer_notes: Optional[List[str]] = None,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow({h: r.get(h, "") for h in headers})

    lines = [f"# {title}", ""]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
    if footer_notes:
        lines.append("")
        lines.extend(footer_notes)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_json_records(runs_dir: Path) -> List[Dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    records: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.glob("*.json")):
        try:
            records.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return records


def compute_steps_to_90pct(history: Sequence[Dict[str, Any]], best_val_acc: Optional[float] = None) -> Optional[int]:
    """Return the first logged step where val_acc >= 0.90 * best_val_acc."""
    if not history:
        return None
    accs = [float(h["val_acc"]) for h in history if h.get("val_acc") is not None]
    if not accs:
        return None
    peak = float(best_val_acc) if best_val_acc is not None else max(accs)
    threshold = 0.90 * peak - 1e-12
    for h in history:
        if h.get("val_acc") is not None and float(h["val_acc"]) >= threshold:
            return int(h["step"])
    return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        out = float(val)
        return out if np.isfinite(out) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Table 2.1: Step 1 Classifiers vs. M1 Baselines
# ---------------------------------------------------------------------------
def aggregate_table_2_1(runs_dir: Path, tables_dir: Path) -> Dict[str, Any]:
    records = _load_json_records(runs_dir)
    by_id = {str(r.get("run_id", "")): r for r in records}

    s1_runs = [
        r for r in records
        if r.get("config", {}).get("step") == "step1_classifiers"
        or str(r.get("run_id", "")).startswith("m2_s1_")
    ]
    completed_s1 = [r for r in s1_runs if r.get("status") == "completed"]

    by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ARCH_ORDER}
    for r in completed_s1:
        arch = r.get("config", {}).get("arch")
        if arch in by_arch:
            by_arch[arch].append(r)

    trial_limit_violations: Dict[str, int] = {}
    winners: Dict[str, Dict[str, Any]] = {}
    for arch in ARCH_ORDER:
        if len(by_arch[arch]) > 4:
            trial_limit_violations[arch] = len(by_arch[arch])
        if by_arch[arch]:
            winners[arch] = max(
                by_arch[arch],
                key=lambda x: float(x.get("final_metrics", {}).get("best_val_macro_f1", -1.0)),
            )

    overall_winner_arch = (
        max(winners.keys(), key=lambda a: float(winners[a]["final_metrics"]["best_val_macro_f1"]))
        if winners
        else None
    )

    headers = [
        "classifier", "winning_run_id", "total_params", "val_top1_acc_pct", "val_macro_f1_pct",
        "test_top1_acc_pct", "test_macro_f1_pct", "train_time_sec", "peak_gpu_mb", "notes",
    ]
    rows: List[Dict[str, Any]] = []
    for arch in ARCH_ORDER:
        w = winners.get(arch)
        if w is None:
            rows.append({"classifier": ARCH_LABELS[arch], "notes": "pending Step 1"})
            continue
        fm = w.get("final_metrics", {})
        is_overall = arch == overall_winner_arch
        rows.append(
            {
                "classifier": ARCH_LABELS[arch],
                "winning_run_id": w["run_id"],
                "total_params": fm.get("total_params", ""),
                "val_top1_acc_pct": _fmt_pct(_safe_float(fm.get("best_val_acc"))),
                "val_macro_f1_pct": _fmt_pct(_safe_float(fm.get("best_val_macro_f1"))),
                "test_top1_acc_pct": _fmt_pct(_safe_float(fm.get("test_acc"))),
                "test_macro_f1_pct": _fmt_pct(_safe_float(fm.get("test_macro_f1"))),
                "train_time_sec": _fmt_num(_safe_float(w.get("training_time_sec")), 1),
                "peak_gpu_mb": _fmt_num(_safe_float(w.get("peak_vram_mb")), 1),
                "notes": (
                    "M2 Step 1 WINNER (by VAL Macro-F1; handed off to Steps 2 & 5)"
                    if is_overall
                    else "M2 Step 1 scratch family best (VAL selection)"
                ),
            }
        )

    m1_test_fallback: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    t13_csv = tables_dir / "table_1_3.csv"
    if t13_csv.is_file():
        with open(t13_csv, "r", newline="", encoding="utf-8") as f:
            for erow in csv.DictReader(f):
                erid = str(erow.get("run_id", erow.get("winning_run_id", ""))).strip()
                t_acc = _safe_float(erow.get("test_acc", erow.get("test_top1_acc_pct")))
                t_f1 = _safe_float(erow.get("test_macro_f1", erow.get("test_macro_f1_pct")))
                if erid and t_acc is not None and t_f1 is not None:
                    # Normalize percentage vs [0,1] scale
                    if t_acc > 1.0:
                        t_acc /= 100.0
                    if t_f1 > 1.0:
                        t_f1 /= 100.0
                    m1_test_fallback[erid] = (t_acc, t_f1)
    # Also preserve existing table_2_1_classifiers.csv TEST metrics for M1 refs if present
    existing_t21 = tables_dir / "table_2_1_classifiers.csv"
    if existing_t21.is_file():
        with open(existing_t21, "r", newline="", encoding="utf-8") as f:
            for erow in csv.DictReader(f):
                erid = str(erow.get("winning_run_id", "")).strip()
                t_acc = _safe_float(erow.get("test_top1_acc_pct"))
                t_f1 = _safe_float(erow.get("test_macro_f1_pct"))
                if erid and erid not in m1_test_fallback and t_acc is not None and t_f1 is not None:
                    m1_test_fallback[erid] = (t_acc / 100.0, t_f1 / 100.0)

    for ref_id, label, val_leaked in M1_REF_SPECS:
        ref = by_id.get(ref_id)
        if ref is None:
            rows.append({"classifier": label, "winning_run_id": ref_id, "notes": "missing run JSON"})
            continue
        fm = ref.get("final_metrics", {})
        test_acc = _safe_float(fm.get("test_acc"))
        test_f1 = _safe_float(fm.get("test_macro_f1"))
        if (test_acc is None or test_f1 is None) and ref_id in m1_test_fallback:
            fb_acc, fb_f1 = m1_test_fallback[ref_id]
            test_acc = test_acc if test_acc is not None else fb_acc
            test_f1 = test_f1 if test_f1 is not None else fb_f1
        rows.append(
            {
                "classifier": label,
                "winning_run_id": ref_id,
                "total_params": fm.get("total_params", ""),
                "val_top1_acc_pct": "N/A (leaked)" if val_leaked else _fmt_pct(_safe_float(fm.get("best_val_acc"))),
                "val_macro_f1_pct": "N/A (leaked)" if val_leaked else _fmt_pct(_safe_float(fm.get("best_val_macro_f1"))),
                "test_top1_acc_pct": _fmt_pct(test_acc),
                "test_macro_f1_pct": _fmt_pct(test_f1),
                "train_time_sec": _fmt_num(_safe_float(ref.get("training_time_sec")), 1),
                "peak_gpu_mb": _fmt_num(_safe_float(ref.get("peak_vram_mb")), 1),
                "notes": (
                    "ImageNet-1k pretrained; VAL leaked — compare TEST only"
                    if val_leaked
                    else "M1 reference baseline (100% labels)"
                ),
            }
        )

    notes = [
        "- Compiled directly from `results/runs/*.json`.",
        "- Step 1 winner selected strictly by highest VAL Macro-F1; each family best evaluated once on TEST.",
    ]
    if trial_limit_violations:
        notes.append(f"- **WARNING:** Trial limit (>4) exceeded: {trial_limit_violations}")

    _write_csv_and_md(
        tables_dir / "table_2_1_classifiers.csv",
        tables_dir / "table_2_1_classifiers.md",
        headers,
        rows,
        "Table 2.1: Milestone 2 Step 1 Classifiers from Scratch vs. M1 Baselines (100% Labels)",
        footer_notes=notes,
    )
    return {
        "overall_winner_arch": overall_winner_arch,
        "overall_winner_run_id": winners[overall_winner_arch]["run_id"] if overall_winner_arch else None,
        "family_counts": {a: len(by_arch[a]) for a in ARCH_ORDER},
        "trial_limit_violations": trial_limit_violations,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Table 2.2: Step 2 Five Optimisers Study
# ---------------------------------------------------------------------------
def aggregate_table_2_2(runs_dir: Path, tables_dir: Path) -> Dict[str, Any]:
    records = _load_json_records(runs_dir)
    s2_runs = [
        r for r in records
        if r.get("config", {}).get("step") == "step2_optimisers"
        or str(r.get("run_id", "")).startswith(("m2_s2_", "opt_"))
    ]
    completed = [r for r in s2_runs if r.get("status") == "completed"]

    headers = [
        "optimiser", "run_id", "lr", "seed", "best_val_acc_pct", "best_val_macro_f1_pct",
        "steps_to_90pct", "train_time_sec", "test_acc_pct", "test_macro_f1_pct", "notes",
    ]
    rows: List[Dict[str, Any]] = []

    if not completed:
        rows.append({"optimiser": "pending Step 2", "notes": "No completed Step 2 optimiser JSONs found yet."})
        _write_csv_and_md(
            tables_dir / "table_2_2_optimisers.csv",
            tables_dir / "table_2_2_optimisers.md",
            headers,
            rows,
            "Table 2.2: Five Optimisers Study (Pending Step 2 JSONs)",
        )
        return {"status": "pending", "num_runs": 0, "best_setting": None, "rows": rows}

    # Group by (optimiser, lr) to detect 3-seed confirmation runs
    groups: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
    for r in completed:
        cfg = r.get("config", {})
        fm = r.get("final_metrics", {})
        opt_name = str(cfg.get("optimizer", cfg.get("optimiser", "unknown")))
        lr = cfg.get("lr")
        val_acc = _safe_float(fm.get("best_val_acc"))
        steps_90 = fm.get("steps_to_90pct")
        if steps_90 is None:
            steps_90 = compute_steps_to_90pct(r.get("history", []), val_acc)

        groups.setdefault((opt_name, lr), []).append(r)
        rows.append(
            {
                "optimiser": opt_name,
                "run_id": r.get("run_id", ""),
                "lr": lr if lr is not None else "",
                "seed": r.get("seed", cfg.get("seed", 42)),
                "best_val_acc_pct": _fmt_pct(val_acc),
                "best_val_macro_f1_pct": _fmt_pct(_safe_float(fm.get("best_val_macro_f1"))),
                "steps_to_90pct": steps_90 if steps_90 is not None else "",
                "train_time_sec": _fmt_num(_safe_float(r.get("training_time_sec")), 1),
                "test_acc_pct": _fmt_pct(_safe_float(fm.get("test_acc"))),
                "test_macro_f1_pct": _fmt_pct(_safe_float(fm.get("test_macro_f1"))),
                "notes": "best seed / TEST once" if fm.get("test_macro_f1") is not None else "",
            }
        )

    best_run = max(
        completed,
        key=lambda r: float(r.get("final_metrics", {}).get("best_val_macro_f1", -1.0)),
    )
    best_cfg = best_run.get("config", {})
    best_setting = {
        "run_id": best_run.get("run_id"),
        "optimizer": best_cfg.get("optimizer", best_cfg.get("optimiser")),
        "lr": best_cfg.get("lr"),
        "weight_decay": best_cfg.get("weight_decay"),
        "val_macro_f1": _safe_float(best_run.get("final_metrics", {}).get("best_val_macro_f1")),
    }

    notes = [f"- Compiled from {len(completed)} completed Step 2 run JSON(s)."]
    for (opt_name, lr), g_runs in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if len(g_runs) >= 2:
            f1s = [float(x["final_metrics"]["best_val_macro_f1"]) for x in g_runs if x.get("final_metrics", {}).get("best_val_macro_f1") is not None]
            if f1s:
                m, sd = mean_and_sample_sd(f1s)
                notes.append(
                    f"- 3-seed summary for **{opt_name} (lr={lr})** ({len(f1s)} seeds): "
                    f"VAL Macro-F1 = **{m*100:.2f} ± {sd*100:.2f}%**."
                )

    _write_csv_and_md(
        tables_dir / "table_2_2_optimisers.csv",
        tables_dir / "table_2_2_optimisers.md",
        headers,
        rows,
        "Table 2.2: Milestone 2 Step 2 Five Optimisers Study",
        footer_notes=notes,
    )
    return {"status": "completed", "num_runs": len(completed), "best_setting": best_setting, "rows": rows}


# ---------------------------------------------------------------------------
# Table 2.3: Generation Comparison (M1 VAE vs. Step 4 VAE-GAN)
# ---------------------------------------------------------------------------
def _extract_gen_eval_metrics(records: Sequence[Dict[str, Any]], key_hint: str) -> Dict[str, Optional[float]]:
    """Find optional Step 3 / Step 4 evaluation JSON metrics (FID 5k & classifier agreement)."""
    for r in records:
        rid = str(r.get("run_id", "")).lower()
        task = str(r.get("task", r.get("config", {}).get("step", ""))).lower()
        if not any(tag in task or tag in rid for tag in ("step3", "eval_gen", "generation", "vaegan_eval")):
            continue
        metrics = r.get("final_metrics", r.get("metrics", r))
        # Direct top-level match or nested under model key
        nested = r.get(key_hint) if isinstance(r.get(key_hint), dict) else None
        if nested is not None:
            return {
                "fid_5000": _safe_float(nested.get("fid_5000", nested.get("fid"))),
                "classifier_agreement_pct": _safe_float(
                    nested.get("classifier_agreement_pct", nested.get("classifier_agreement"))
                ),
            }
        if key_hint in rid:
            return {
                "fid_5000": _safe_float(metrics.get("fid_5000", metrics.get("fid"))),
                "classifier_agreement_pct": _safe_float(
                    metrics.get("classifier_agreement_pct", metrics.get("classifier_agreement"))
                ),
            }
    return {"fid_5000": None, "classifier_agreement_pct": None}


def aggregate_table_2_3(
    runs_dir: Path,
    tables_dir: Path,
    vae_runs_dir: Optional[Path] = Path("results/vae/runs"),
) -> Dict[str, Any]:
    records = _load_json_records(runs_dir)
    by_id = {str(r.get("run_id", "")): r for r in records}

    # Carried-over M1 VAE baseline (supports top-level fields in M1 vae_run5_beta4.json)
    vae_mse: Optional[float] = None
    vae_mae: Optional[float] = None
    vae_time: Any = "M1 baseline"
    vae_d = 128
    if vae_runs_dir is not None and (vae_runs_dir / "vae_run5_beta4.json").is_file():
        vrec = json.loads((vae_runs_dir / "vae_run5_beta4.json").read_text(encoding="utf-8"))
        vfm = vrec.get("final_metrics", {})
        vae_mse = _safe_float(
            vrec.get("final_val_mse", vfm.get("val_mse", vfm.get("best_val_mse", vrec.get("best_val_mse"))))
        )
        vae_mae = _safe_float(vrec.get("final_val_mae", vfm.get("val_mae")))
        vae_time = _fmt_num(_safe_float(vrec.get("train_time_s", vrec.get("training_time_sec"))), 2) or "M1 baseline"
        vae_d = int(vrec.get("config", {}).get("latent_dim", 128))

    # Stable Step 4 VAE-GAN run
    gan_rec = by_id.get("vaegan_stable_sn_ttur")
    if gan_rec is None:
        stable_candidates = [
            r for r in records
            if str(r.get("run_id", "")).startswith("vaegan_") and r.get("status") == "stable"
        ]
        gan_rec = stable_candidates[0] if stable_candidates else None

    failed_gan_runs = [
        r["run_id"]
        for r in records
        if str(r.get("run_id", "")).startswith("vaegan_")
        and (r.get("status") == "failed" or "fail" in str(r.get("run_id", "")).lower())
    ]

    # Pull optional FID / agreement from Step 3/4 eval JSONs or existing Step 4 table_2_3_vaegan_comparison.csv
    vae_eval = _extract_gen_eval_metrics(records, "vae")
    gan_eval = _extract_gen_eval_metrics(records, "vaegan")

    s3_vae = by_id.get("step3_generation_vae_beta4")
    if s3_vae is None and (runs_dir / "step3_generation_vae_beta4.json").is_file():
        s3_vae = json.loads((runs_dir / "step3_generation_vae_beta4.json").read_text(encoding="utf-8"))
    if s3_vae is not None:
        if vae_eval["fid_5000"] is None:
            vae_eval["fid_5000"] = _safe_float(s3_vae.get("fid_5000_classcond", s3_vae.get("fid_5000")))
        if vae_eval["classifier_agreement_pct"] is None:
            vae_eval["classifier_agreement_pct"] = _safe_float(s3_vae.get("classifier_agreement_pct"))
        if vae_mse is None:
            vae_mse = _safe_float(s3_vae.get("val_mse_0_1"))
        if vae_mae is None:
            vae_mae = _safe_float(s3_vae.get("val_mae_0_1"))

    s4_gan = by_id.get("step4_generation_vaegan")
    if s4_gan is None and (runs_dir / "step4_generation_vaegan.json").is_file():
        s4_gan = json.loads((runs_dir / "step4_generation_vaegan.json").read_text(encoding="utf-8"))
    if s4_gan is not None:
        if gan_eval["fid_5000"] is None:
            gan_eval["fid_5000"] = _safe_float(s4_gan.get("fid_5000_classcond", s4_gan.get("fid_5000")))
        if gan_eval["classifier_agreement_pct"] is None:
            gan_eval["classifier_agreement_pct"] = _safe_float(s4_gan.get("classifier_agreement_pct"))

    existing_csv = tables_dir / "table_2_3_vaegan_comparison.csv"
    if existing_csv.is_file():
        with open(existing_csv, "r", newline="", encoding="utf-8") as f:
            for erow in csv.DictReader(f):
                model_l = erow.get("model", "").lower()
                if "vae-gan" in model_l or "vaegan" in model_l:
                    if gan_eval["fid_5000"] is None:
                        gan_eval["fid_5000"] = _safe_float(erow.get("fid_5000"))
                    if gan_eval["classifier_agreement_pct"] is None:
                        gan_eval["classifier_agreement_pct"] = _safe_float(erow.get("classifier_agreement_pct"))
                elif "vae" in model_l:
                    if vae_mse is None:
                        vae_mse = _safe_float(erow.get("val_mse_0_1"))
                    if vae_mae is None:
                        vae_mae = _safe_float(erow.get("val_mae_0_1"))
                    if vae_eval["fid_5000"] is None:
                        vae_eval["fid_5000"] = _safe_float(erow.get("fid_5000"))
                    if vae_eval["classifier_agreement_pct"] is None:
                        vae_eval["classifier_agreement_pct"] = _safe_float(erow.get("classifier_agreement_pct"))

    # If Step 4 JSON stores init_val_metrics, use it for VAE MSE/MAE fallback
    if gan_rec is not None:
        init_m = gan_rec.get("init_val_metrics", {})
        if vae_mse is None:
            vae_mse = _safe_float(init_m.get("val_mse"))
        if vae_mae is None:
            vae_mae = _safe_float(init_m.get("val_mae"))

    headers = [
        "model", "latent_dim", "val_mse_0_1", "val_mae_0_1", "train_time_sec",
        "fid_5000", "classifier_agreement_pct", "notes",
    ]
    rows: List[Dict[str, Any]] = [
        {
            "model": "M1 ConvVAE (vae_run5_beta4, beta=4.0)",
            "latent_dim": vae_d,
            "val_mse_0_1": _fmt_num(vae_mse, 6),
            "val_mae_0_1": _fmt_num(vae_mae, 6),
            "train_time_sec": vae_time,
            "fid_5000": _fmt_num(vae_eval["fid_5000"], 2) if vae_eval["fid_5000"] is not None else "pending Step 3",
            "classifier_agreement_pct": (
                _fmt_num(vae_eval["classifier_agreement_pct"], 2)
                if vae_eval["classifier_agreement_pct"] is not None
                else "pending Step 2/3"
            ),
            "notes": "Carried-over M1 winner (no adversarial loss)",
        }
    ]
    if gan_rec is not None:
        gfm = gan_rec.get("final_val_metrics", {})
        rows.append(
            {
                "model": f"Step 4 VAE-GAN ({gan_rec['run_id']})",
                "latent_dim": gan_rec.get("config", {}).get("latent_dim", 128),
                "val_mse_0_1": _fmt_num(_safe_float(gfm.get("val_mse")), 6),
                "val_mae_0_1": _fmt_num(_safe_float(gfm.get("val_mae")), 6),
                "train_time_sec": _fmt_num(_safe_float(gan_rec.get("training_time_sec")), 2),
                "fid_5000": _fmt_num(gan_eval["fid_5000"], 2) if gan_eval["fid_5000"] is not None else "pending Step 3",
                "classifier_agreement_pct": (
                    _fmt_num(gan_eval["classifier_agreement_pct"], 2)
                    if gan_eval["classifier_agreement_pct"] is not None
                    else "pending Step 2/3"
                ),
                "notes": "From-scratch SN Discriminator, LS=0.1, TTUR, lambda=5.0",
            }
        )
    else:
        rows.append({"model": "Step 4 VAE-GAN", "notes": "pending Step 4 stable run"})

    lower_fid_generator: Optional[str] = None
    if vae_eval["fid_5000"] is not None and gan_eval["fid_5000"] is not None:
        lower_fid_generator = "vaegan" if gan_eval["fid_5000"] < vae_eval["fid_5000"] else "vae"

    notes = [
        f"- Documented failed discriminator runs ({len(failed_gan_runs)}): "
        + (", ".join(f"`{rid}`" for rid in failed_gan_runs) if failed_gan_runs else "none"),
        (
            f"- Lower-FID generator for Step 5: **`{lower_fid_generator}`**"
            if lower_fid_generator
            else "- Lower-FID generator for Step 5: **pending numeric 5k FID from Step 3 `eval_gen.py`**."
        ),
    ]
    _write_csv_and_md(
        tables_dir / "table_2_3_generation.csv",
        tables_dir / "table_2_3_generation.md",
        headers,
        rows,
        "Table 2.3: Generation Comparison (M1 ConvVAE vs. Step 4 VAE-GAN)",
        footer_notes=notes,
    )
    return {
        "lower_fid_generator": lower_fid_generator,
        "vae_fid_5000": vae_eval["fid_5000"],
        "vaegan_fid_5000": gan_eval["fid_5000"],
        "failed_gan_runs": failed_gan_runs,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Table 2.4 & Figure 8: Step 5 Usefulness at 10% Labels
# ---------------------------------------------------------------------------
def _verdict_label(mean_0: float, sd_0: float, mean_1: float, sd_1: float) -> Tuple[str, bool, float, float]:
    sig, gap, threshold = is_significant_3seed(mean_1, sd_1, mean_0, sd_0)
    if not sig:
        return "TIE (within seed noise)", False, gap, threshold
    if mean_1 > mean_0:
        return "HELP (real gain)", True, gap, threshold
    return "HARM (real drop)", True, gap, threshold


def aggregate_table_2_4(runs_dir: Path, tables_dir: Path) -> Dict[str, Any]:
    records = _load_json_records(runs_dir)
    s5_runs = [
        r for r in records
        if r.get("config", {}).get("step") == "step5_usefulness"
        or str(r.get("run_id", "")).startswith("m2_s5_")
    ]
    completed = [r for r in s5_runs if r.get("status") == "completed"]

    by_ratio: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    for r in completed:
        ratio = r.get("config", {}).get("ratio")
        if ratio in (0, 1):
            by_ratio[int(ratio)].append(r)

    for ratio in (0, 1):
        by_ratio[ratio].sort(key=lambda r: int(r.get("seed", r.get("config", {}).get("seed", 0))))

    headers = [
        "condition", "ratio", "num_seeds", "n_real", "n_generated", "generator",
        "val_acc_pct", "val_macro_f1_pct", "test_acc_pct", "test_macro_f1_pct", "run_ids",
    ]
    rows: List[Dict[str, Any]] = []
    stats: Dict[int, Dict[str, Dict[str, Any]]] = {0: {}, 1: {}}
    metric_specs = [
        ("best_val_acc", "val_acc", "val_acc_pct"),
        ("best_val_macro_f1", "val_macro_f1", "val_macro_f1_pct"),
        ("test_acc", "test_acc", "test_acc_pct"),
        ("test_macro_f1", "test_macro_f1", "test_macro_f1_pct"),
    ]

    for ratio, label in [(0, "10% Real Only"), (1, "10% Real + 1:1 Generated")]:
        runs = by_ratio[ratio]
        if not runs:
            rows.append({"condition": label, "ratio": ratio, "num_seeds": 0, "notes": "pending Step 5"})
            continue

        cfg0 = runs[0].get("config", {})
        row: Dict[str, Any] = {
            "condition": label,
            "ratio": ratio,
            "num_seeds": len(runs),
            "n_real": cfg0.get("n_real", ""),
            "n_generated": cfg0.get("n_generated", 0),
            "generator": cfg0.get("generator_name") or ("none" if ratio == 0 else "unknown"),
            "run_ids": ", ".join(r["run_id"] for r in runs),
        }
        for fm_key, stat_key, col in metric_specs:
            vals = [
                float(r["final_metrics"][fm_key])
                for r in runs
                if _safe_float(r.get("final_metrics", {}).get(fm_key)) is not None
            ]
            if vals:
                mean_v, sd_v = mean_and_sample_sd(vals)
                row[col] = f"{mean_v * 100.0:.2f} ± {sd_v * 100.0:.2f}"
                stats[ratio][stat_key] = {"mean": mean_v, "sd": sd_v, "values": vals}
            else:
                row[col] = ""
        rows.append(row)

    verdicts: Dict[str, Dict[str, Any]] = {}
    sig_notes = [
        "## Slide 38 3-Seed Significance Rule (`|mean_1 - mean_0| > max(SD_0, SD_1)`)",
        "",
        "- Zero label leakage enforced: Ratio 1 per-class Gaussians fitted strictly on `train_10pct_indices`.",
    ]
    for _fm_key, stat_key, _col in metric_specs:
        s0 = stats[0].get(stat_key)
        s1 = stats[1].get(stat_key)
        if s0 is None or s1 is None:
            continue
        label, sig, gap, threshold = _verdict_label(s0["mean"], s0["sd"], s1["mean"], s1["sd"])
        verdicts[stat_key] = {
            "mean_0": s0["mean"],
            "sd_0": s0["sd"],
            "mean_1": s1["mean"],
            "sd_1": s1["sd"],
            "delta_1_minus_0": s1["mean"] - s0["mean"],
            "gap": gap,
            "max_sd": threshold,
            "significant": sig,
            "verdict": label,
        }
        sig_notes.append(
            f"- **{stat_key}**: Ratio 0 = {s0['mean']*100:.2f}±{s0['sd']*100:.2f}% vs. "
            f"Ratio 1 = {s1['mean']*100:.2f}±{s1['sd']*100:.2f}% | "
            f"gap = {gap*100:.2f} vs. max(SD) = {threshold*100:.2f} -> **{label}**"
        )

    _write_csv_and_md(
        tables_dir / "table_2_4_usefulness.csv",
        tables_dir / "table_2_4_usefulness.md",
        headers,
        rows,
        "Table 2.4: Generated Images as Training Data at 10% Labels (Ratio 0 vs. Ratio 1)",
        footer_notes=sig_notes,
    )
    return {
        "status": "completed" if (by_ratio[0] and by_ratio[1]) else "pending",
        "num_runs": len(completed),
        "stats": stats,
        "verdicts": verdicts,
        "rows": rows,
    }


def plot_fig8_usefulness(
    t24_summary: Dict[str, Any],
    out_path: Path = Path("results/figures/fig8_usefulness_10pct.png"),
) -> Optional[Path]:
    """Plot Figure 8: Ratio 0 vs. Ratio 1 accuracy & Macro-F1 with 3-seed spread."""
    stats = t24_summary.get("stats", {})
    verdicts = t24_summary.get("verdicts", {})
    if not stats.get(0) or not stats.get(1):
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=160)
    panels = [
        (axes[0], "A. Top-1 Accuracy (%) — 3-Seed Spread", [("val_acc", "VAL"), ("test_acc", "TEST")]),
        (axes[1], "B. Macro-F1 (%) — 3-Seed Spread", [("val_macro_f1", "VAL"), ("test_macro_f1", "TEST")]),
    ]
    colors = {0: "#0F3557", 1: "#2F855A"}
    rng = np.random.default_rng(0)

    for ax, title, metrics in panels:
        x_positions = np.arange(len(metrics))
        width = 0.34
        present_any = False

        for r_idx, ratio in enumerate((0, 1)):
            offset = (r_idx - 0.5) * width
            means, sds, xs = [], [], []
            for i, (m_key, _m_lbl) in enumerate(metrics):
                entry = stats[ratio].get(m_key)
                if entry is None:
                    continue
                present_any = True
                means.append(entry["mean"] * 100.0)
                sds.append(entry["sd"] * 100.0)
                xs.append(x_positions[i] + offset)
                pts = [v * 100.0 for v in entry["values"]]
                jitter = rng.uniform(-0.04, 0.04, size=len(pts))
                ax.scatter(
                    np.full(len(pts), x_positions[i] + offset) + jitter,
                    pts,
                    color="#1a202c",
                    alpha=0.8,
                    s=28,
                    zorder=4,
                    label="Individual seeds" if (r_idx == 0 and i == 0) else None,
                )

            if means:
                lbl = "Ratio 0 (10% real only)" if ratio == 0 else "Ratio 1 (10% real + 1:1 gen)"
                ax.bar(
                    xs,
                    means,
                    width=width * 0.92,
                    yerr=sds,
                    capsize=5,
                    color=colors[ratio],
                    alpha=0.82,
                    edgecolor="#1a202c",
                    linewidth=0.8,
                    label=lbl,
                    zorder=2,
                )
                for xp, mv, sv in zip(xs, means, sds):
                    ax.text(xp, mv + sv + 1.2, f"{mv:.1f}±{sv:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

        if present_any:
            ax.set_xticks(x_positions)
            x_labels = []
            for m_key, m_lbl in metrics:
                vd = verdicts.get(m_key, {}).get("verdict", "")
                short_v = vd.split(" ")[0] if vd else ""
                x_labels.append(f"{m_lbl}\n({short_v})" if short_v else m_lbl)
            ax.set_xticklabels(x_labels, fontsize=9.5)
            ax.set_ylabel("Score (%)")
            ax.set_ylim(0, 105)
            ax.grid(axis="y", alpha=0.25, zorder=0)
            ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F3557")
            ax.legend(fontsize=7.8, loc="lower right")

    fig.suptitle(
        "Figure 8: Step 5 Usefulness at 10% Labels — Ratio 0 vs. Ratio 1 (Zero Label Leakage, 3 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F3557",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# m2-final Readiness Audit
# ---------------------------------------------------------------------------
def audit_m2_deliverables(repo_root: Path = Path(".")) -> Dict[str, Any]:
    """Audit required Milestone 2 tables, figures, predictions.md, and checkpoints.csv integrity."""
    repo_root = Path(repo_root)
    tables_dir = repo_root / "results" / "tables"
    figures_dir = repo_root / "results" / "figures"

    required_tables = {
        "Table 2.1": any((tables_dir / n).is_file() for n in ("table_2_1_classifiers.csv", "table_2_1_classifiers.md")),
        "Table 2.2": any((tables_dir / n).is_file() for n in ("table_2_2_optimisers.csv", "table_2_2_optimisers.md")),
        "Table 2.3": any(
            (tables_dir / n).is_file()
            for n in ("table_2_3_generation.csv", "table_2_3_vaegan_comparison.csv")
        ),
        "Table 2.4": any((tables_dir / n).is_file() for n in ("table_2_4_usefulness.csv", "table_2_4_usefulness.md")),
    }

    fig_files = [p.name.lower() for p in figures_dir.glob("*.png")] if figures_dir.is_dir() else []
    required_figures = {
        "Fig 1 (classifiers)": any(n == "fig1_classifiers.png" for n in fig_files),
        "Fig 2 (optimisers)": any(n == "fig2_m2_optimisers.png" for n in fig_files),
        "Fig 3 (N(0,I) vs fitted)": any(n == "fig3_unconditional_samples.png" for n in fig_files),
        "Fig 4 (class samples)": any(n == "fig4_class_samples_vae_vs_vaegan.png" for n in fig_files),
        "Fig 5 (VAL rebuilds)": any(n == "fig5_val_rebuilds_vae_vs_vaegan.png" for n in fig_files),
        "Fig 6 (copy check)": any(n == "fig6_copy_check_vae.png" for n in fig_files),
        "Fig 7 (D loss curves)": any(n == "fig7_vaegan_discriminator_curves.png" for n in fig_files),
        "Fig 8 (Ratio 0 vs 1)": any(n == "fig8_usefulness_10pct.png" for n in fig_files),
    }

    pred_path = repo_root / "results" / "predictions.md"
    pred_text = pred_path.read_text(encoding="utf-8").lower() if pred_path.is_file() else ""
    predictions_present = {
        "Step 1": "step 1 predictions" in pred_text,
        "Step 2": "step 2 predictions" in pred_text and "optimiser" in pred_text,
        "Step 3": "step 3 prediction" in pred_text,
        "Step 4": "step 4 predictions" in pred_text,
        "Step 5": "step 5 predictions" in pred_text,
    }

    # Check checkpoints.csv column count consistency
    ckpt_csv = repo_root / "results" / "checkpoints.csv"
    malformed_rows: List[Dict[str, Any]] = []
    header_cols = 0
    if ckpt_csv.is_file():
        with open(ckpt_csv, "r", newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        if reader:
            header_cols = len(reader[0])
            for line_no, row in enumerate(reader[1:], start=2):
                if row and len(row) != header_cols:
                    malformed_rows.append({"line": line_no, "num_cols": len(row), "expected": header_cols, "run_id": row[0]})

    return {
        "required_tables": required_tables,
        "required_figures": required_figures,
        "predictions_present": predictions_present,
        "checkpoints_csv_header_cols": header_cols,
        "checkpoints_csv_malformed_rows": malformed_rows,
        "ready_for_m2_final": (
            all(required_tables.values())
            and all(required_figures.values())
            and all(predictions_present.values())
            and not malformed_rows
        ),
    }


def aggregate_m2_all(
    runs_dir: Path = Path("results/runs"),
    out_dir: Path = Path("results/tables"),
    vae_runs_dir: Optional[Path] = Path("results/vae/runs"),
    include_fig8: bool = False,
    fig8_path: Path = Path("results/figures/fig8_usefulness_10pct.png"),
) -> Dict[str, Any]:
    """Compile Tables 2.1-2.4 from results/runs/*.json and optionally plot Figure 8."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t21 = aggregate_table_2_1(runs_dir, out_dir)
    t22 = aggregate_table_2_2(runs_dir, out_dir)
    t23 = aggregate_table_2_3(runs_dir, out_dir, vae_runs_dir=vae_runs_dir)
    t24 = aggregate_table_2_4(runs_dir, out_dir)
    fig8_written = plot_fig8_usefulness(t24, out_path=fig8_path) if include_fig8 else None
    return {
        "table_2_1": t21,
        "table_2_2": t22,
        "table_2_3": t23,
        "table_2_4": t24,
        "fig8_path": str(fig8_written) if fig8_written else None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aggregate Milestone 2 Tables 2.1-2.4, Figure 8, and m2-final audit.")
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p.add_argument("--vae-runs-dir", type=Path, default=Path("results/vae/runs"))
    p.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    p.add_argument("--include-fig8", action="store_true")
    p.add_argument("--fig8-path", type=Path, default=Path("results/figures/fig8_usefulness_10pct.png"))
    p.add_argument("--audit", action="store_true", help="Print m2-final deliverables readiness report.")
    p.add_argument("--repo-root", type=Path, default=Path("."))
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = aggregate_m2_all(
        runs_dir=args.runs_dir,
        out_dir=args.out_dir,
        vae_runs_dir=args.vae_runs_dir,
        include_fig8=args.include_fig8,
        fig8_path=args.fig8_path,
    )
    print(f"[OK] Table 2.1 winner: {summary['table_2_1']['overall_winner_run_id']}")
    print(f"[OK] Table 2.2 status: {summary['table_2_2']['status']} ({summary['table_2_2']['num_runs']} runs)")
    print(f"[OK] Table 2.3 lower-FID generator: {summary['table_2_3']['lower_fid_generator']}")
    print(f"[OK] Table 2.4 status: {summary['table_2_4']['status']} ({summary['table_2_4']['num_runs']} runs)")
    if summary["fig8_path"]:
        print(f"[OK] Wrote Figure 8 -> {summary['fig8_path']}")
    print(f"[OK] Wrote Tables 2.1-2.4 to {args.out_dir}")

    if args.audit:
        report = audit_m2_deliverables(args.repo_root)
        print("\n=== Milestone 2 Final Readiness Audit ===")
        print("Tables      :", report["required_tables"])
        print("Figures     :", report["required_figures"])
        print("Predictions :", report["predictions_present"])
        if report["checkpoints_csv_malformed_rows"]:
            print("checkpoints.csv malformed rows:", report["checkpoints_csv_malformed_rows"])
        print("ready_for_m2_final:", report["ready_for_m2_final"])


if __name__ == "__main__":
    main()
