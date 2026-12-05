"""Metrics and automatic Table 1.3 & Table 1.4 aggregator (CSE473 Milestone 1, Step 4B — Habib).

Pure Python standard library implementation (no heavy ML dependencies required) so
tables and unit tests can be regenerated anywhere directly from results/runs/*.json.

Key rules enforced:
  * Winning 100% hyperparameter trial per classifier is selected strictly by
    argmax(best_val_macro_f1) among completed runs (never TEST).
  * Pretrained ResNet-18 VAL metrics are explicitly flagged as leaked (compare on TEST only).
  * 10% label-efficiency rows aggregate 3 seeds with mean +/- sample SD (ddof=1).
  * Significance rule: |mean_A - mean_b| > max(SD_A, SD_B).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CLASSIFIER_SPECS: List[Tuple[str, str]] = [
    ("frozen_linear", "Classifier 1a: Frozen Linear"),
    ("frozen_mlp", "Classifier 1b: Frozen MLP"),
    ("finetune", "Classifier 2: Fine-Tuned AE"),
    ("supervised_baseline", "Classifier 3: Supervised Baseline"),
    ("pretrained_resnet18", "Classifier 4: Pretrained ResNet-18 (Ref)"),
]

LABEL_EFFICIENCY_MODES: List[Tuple[str, str]] = [
    ("frozen_linear", "Classifier 1a: Frozen Linear"),
    ("finetune", "Classifier 2: Fine-Tuned AE"),
    ("supervised_baseline", "Classifier 3: Supervised Baseline"),
]


def compute_top1_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute Top-1 classification accuracy in [0, 1]."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    if not y_true:
        raise ValueError("Cannot compute accuracy on empty inputs.")
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == int(yp))
    return correct / len(y_true)


def compute_macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = 10,
) -> Tuple[float, Dict[int, float]]:
    """Compute unweighted Macro-F1 across num_classes and per-class F1 scores."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes

    for yt_raw, yp_raw in zip(y_true, y_pred):
        yt = int(yt_raw)
        yp = int(yp_raw)
        if not (0 <= yt < num_classes) or not (0 <= yp < num_classes):
            raise ValueError(f"Label out of range [0, {num_classes - 1}]: yt={yt}, yp={yp}")
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1

    per_class_f1: Dict[int, float] = {}
    for c in range(num_classes):
        denom = 2 * tp[c] + fp[c] + fn[c]
        per_class_f1[c] = (2.0 * tp[c] / denom) if denom > 0 else 0.0

    macro_f1 = sum(per_class_f1.values()) / num_classes
    return macro_f1, per_class_f1


def mean_and_sample_sd(values: Sequence[float]) -> Tuple[float, float]:
    """Return (mean, sample_sd) using ddof=1 (n - 1 denominator)."""
    n = len(values)
    if n == 0:
        raise ValueError("Cannot compute mean/SD of empty sequence.")
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var)


def is_significant_3seed(
    mean_a: float,
    sd_a: float,
    mean_b: float,
    sd_b: float,
) -> Tuple[bool, float, float]:
    """Apply the course 3-seed rule: real difference iff |mean_A - mean_B| > max(SD_A, SD_B)."""
    gap = abs(mean_a - mean_b)
    threshold = max(sd_a, sd_b)
    return (gap > threshold), gap, threshold


def _infer_classifier_mode(record: Dict[str, Any]) -> Optional[str]:
    """Identify which of the 5 Milestone 1 classifiers produced this run record."""
    cfg = record.get("config", {})
    mode = cfg.get("mode")
    valid = {m for m, _ in CLASSIFIER_SPECS}
    if mode in valid:
        return str(mode)

    run_id = str(record.get("run_id", ""))
    if run_id.startswith("c1a_"):
        return "frozen_linear"
    if run_id.startswith("c1b_"):
        return "frozen_mlp"
    if run_id.startswith("c2_"):
        return "finetune"
    if run_id.startswith("c3_"):
        return "supervised_baseline"
    if run_id.startswith("c4_"):
        return "pretrained_resnet18"
    return None


def _load_extra_test_results(extra_test_json: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Load optional summary JSON (e.g. results/step4a_summary.json) containing test_results."""
    if extra_test_json is None or not Path(extra_test_json).is_file():
        return {}
    with open(extra_test_json, "r", encoding="utf-8") as f:
        payload = json.load(f)
    test_results = payload.get("test_results", {})
    return test_results if isinstance(test_results, dict) else {}


def load_classifier_runs(
    runs_dir: Path,
    extra_test_json: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Read all classifier run JSONs from results/runs/ and normalize fields."""
    runs_dir = Path(runs_dir)
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    extra_tests = _load_extra_test_results(extra_test_json)
    records: List[Dict[str, Any]] = []

    for json_path in sorted(runs_dir.glob("*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        mode = _infer_classifier_mode(raw)
        if mode is None:
            continue  # Skip non-classifier runs (e.g. Step 2 AE runs)

        run_id = str(raw.get("run_id", json_path.stem))
        cfg = raw.get("config", {})
        fm = raw.get("final_metrics", {})
        extra_t = extra_tests.get(run_id, {})

        test_acc = fm.get("test_acc", fm.get("test_top1_accuracy", extra_t.get("top1_accuracy")))
        test_f1 = fm.get("test_macro_f1", extra_t.get("macro_f1"))
        inf_ms = fm.get("inference_ms_per_img", extra_t.get("inference_ms_per_img"))

        records.append(
            {
                "run_id": run_id,
                "mode": mode,
                "member": raw.get("member", ""),
                "status": raw.get("status", "unknown"),
                "seed": int(raw.get("seed", cfg.get("seed", 42))),
                "label_fraction": float(cfg.get("label_fraction", 1.0)),
                "input_size": int(cfg.get("input_size", 64)),
                "lr": cfg.get("lr"),
                "encoder_lr_mult": cfg.get("encoder_lr_mult"),
                "weight_decay": cfg.get("weight_decay"),
                "hidden_dim": cfg.get("hidden_dim"),
                "dropout": cfg.get("dropout"),
                "trainable_params": fm.get("trainable_params", cfg.get("trainable_params")),
                "total_params": fm.get("total_params", cfg.get("total_params")),
                "best_step": fm.get("best_step"),
                "steps_executed": fm.get("steps_executed"),
                "val_acc": fm.get("best_val_acc"),
                "val_macro_f1": fm.get("best_val_macro_f1"),
                "test_acc": float(test_acc) if test_acc is not None else None,
                "test_macro_f1": float(test_f1) if test_f1 is not None else None,
                "training_time_sec": raw.get("training_time_sec"),
                "peak_vram_mb": raw.get("peak_vram_mb"),
                "inference_ms_per_img": float(inf_ms) if inf_ms is not None else None,
                "best_checkpoint": fm.get("best_checkpoint"),
                "checkpoint_sha256": fm.get("checkpoint_sha256"),
                "val_leaked": bool(cfg.get("val_leaked", mode == "pretrained_resnet18")),
                "json_path": str(json_path),
            }
        )
    return records


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100.0:.2f}" if val is not None else ""


def _fmt_mean_sd_pct(values: Sequence[float]) -> Tuple[str, float, float]:
    mean, sd = mean_and_sample_sd(values)
    return f"{mean * 100.0:.2f} ± {sd * 100.0:.2f}", mean, sd


def _fmt_num(val: Optional[float], decimals: int = 1) -> str:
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
        vals = [str(r.get(h, "")) for h in headers]
        lines.append("| " + " | ".join(vals) + " |")
    if footer_notes:
        lines.append("")
        lines.extend(footer_notes)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def select_best_100pct_runs(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Pick the winning 100%-label trial for each mode strictly by argmax(val_macro_f1)."""
    winners: Dict[str, Dict[str, Any]] = {}
    for mode, _ in CLASSIFIER_SPECS:
        candidates = [
            r for r in records
            if r["mode"] == mode
            and abs(r["label_fraction"] - 1.0) < 1e-6
            and r["status"] == "completed"
            and r["val_macro_f1"] is not None
        ]
        if candidates:
            winners[mode] = max(candidates, key=lambda r: float(r["val_macro_f1"]))
    return winners


def aggregate_all(
    runs_dir: Path,
    out_dir: Path,
    extra_test_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate Table 1.3, Table 1.4, and all_classifier_trials.csv from results/runs/*.json."""
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_classifier_runs(runs_dir, extra_test_json=extra_test_json)
    winners_100 = select_best_100pct_runs(records)

    # 1. Audit CSV of every trial across all classifiers
    trial_headers = [
        "run_id", "mode", "status", "label_fraction", "seed", "input_size",
        "lr", "encoder_lr_mult", "weight_decay", "hidden_dim", "dropout",
        "trainable_params", "best_step", "steps_executed",
        "val_acc_pct", "val_macro_f1_pct", "test_acc_pct", "test_macro_f1_pct",
        "training_time_sec", "peak_vram_mb", "inference_ms_per_img",
    ]
    trial_rows = []
    for r in records:
        trial_rows.append(
            {
                "run_id": r["run_id"],
                "mode": r["mode"],
                "status": r["status"],
                "label_fraction": r["label_fraction"],
                "seed": r["seed"],
                "input_size": r["input_size"],
                "lr": r["lr"] if r["lr"] is not None else "",
                "encoder_lr_mult": r["encoder_lr_mult"] if r["encoder_lr_mult"] is not None else "",
                "weight_decay": r["weight_decay"] if r["weight_decay"] is not None else "",
                "hidden_dim": r["hidden_dim"] if r["hidden_dim"] is not None else "",
                "dropout": r["dropout"] if r["dropout"] is not None else "",
                "trainable_params": r["trainable_params"] if r["trainable_params"] is not None else "",
                "best_step": r["best_step"] if r["best_step"] is not None else "",
                "steps_executed": r["steps_executed"] if r["steps_executed"] is not None else "",
                "val_acc_pct": _fmt_pct(r["val_acc"]),
                "val_macro_f1_pct": _fmt_pct(r["val_macro_f1"]),
                "test_acc_pct": _fmt_pct(r["test_acc"]),
                "test_macro_f1_pct": _fmt_pct(r["test_macro_f1"]),
                "training_time_sec": _fmt_num(r["training_time_sec"], 2),
                "peak_vram_mb": _fmt_num(r["peak_vram_mb"], 2),
                "inference_ms_per_img": _fmt_num(r["inference_ms_per_img"], 4),
            }
        )
    with open(out_dir / "all_classifier_trials.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=trial_headers)
        writer.writeheader()
        writer.writerows(trial_rows)

    # 2. Table 1.3: All 5 Classifiers at 100% labels
    t13_headers = [
        "classifier", "winning_run_id", "val_top1_acc_pct", "val_macro_f1_pct",
        "test_top1_acc_pct", "test_macro_f1_pct", "trainable_params", "total_params",
        "train_time_sec", "peak_gpu_mb", "inference_ms_per_img", "notes",
    ]
    t13_rows: List[Dict[str, Any]] = []
    for mode, label in CLASSIFIER_SPECS:
        w = winners_100.get(mode)
        if w is None:
            t13_rows.append({"classifier": label, "notes": "pending"})
            continue
        val_acc_str = _fmt_pct(w["val_acc"])
        val_f1_str = _fmt_pct(w["val_macro_f1"])
        note = "clean VAL selection"
        if w["val_leaked"]:
            val_acc_str = f"{val_acc_str} (leaked)" if val_acc_str else ""
            val_f1_str = f"{val_f1_str} (leaked)" if val_f1_str else ""
            note = f"VAL leaked (ImageNet pretrain, input={w['input_size']}x{w['input_size']}) — compare on TEST only"

        t13_rows.append(
            {
                "classifier": label,
                "winning_run_id": w["run_id"],
                "val_top1_acc_pct": val_acc_str,
                "val_macro_f1_pct": val_f1_str,
                "test_top1_acc_pct": _fmt_pct(w["test_acc"]),
                "test_macro_f1_pct": _fmt_pct(w["test_macro_f1"]),
                "trainable_params": w["trainable_params"] if w["trainable_params"] is not None else "",
                "total_params": w["total_params"] if w["total_params"] is not None else "",
                "train_time_sec": _fmt_num(w["training_time_sec"], 1),
                "peak_gpu_mb": _fmt_num(w["peak_vram_mb"], 1),
                "inference_ms_per_img": _fmt_num(w["inference_ms_per_img"], 4),
                "notes": note,
            }
        )

    _write_csv_and_md(
        csv_path=out_dir / "table_1_3.csv",
        md_path=out_dir / "table_1_3.md",
        headers=t13_headers,
        rows=t13_rows,
        title="Table 1.3: Milestone 1 Classifiers (100% Labels)",
        footer_notes=[
            "- Winning 100% hyperparameter trial per model selected strictly by highest VAL Macro-F1.",
            "- Classifier 4 (Pretrained ResNet-18) was pretrained on ILSVRC-2012 training images (including our TRAIN and VAL); compare on TEST ONLY.",
        ],
    )

    # 3. Table 1.4: Label Efficiency (10% 3-seed mean +/- SD next to 100% results)
    t14_headers = [
        "classifier",
        "val_acc_100_pct", "val_macro_f1_100_pct",
        "test_acc_100_pct", "test_macro_f1_100_pct",
        "val_acc_10_pct", "val_macro_f1_10_pct",
        "test_acc_10_pct", "test_macro_f1_10_pct",
        "num_seeds_10pct", "run_ids_10pct",
    ]
    t14_rows: List[Dict[str, Any]] = []
    stats_10pct: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for mode, label in LABEL_EFFICIENCY_MODES:
        w100 = winners_100.get(mode)
        runs_10 = [
            r for r in records
            if r["mode"] == mode
            and abs(r["label_fraction"] - 0.1) < 1e-6
            and r["status"] == "completed"
        ]
        runs_10.sort(key=lambda r: r["seed"])

        row: Dict[str, Any] = {
            "classifier": label,
            "val_acc_100_pct": _fmt_pct(w100["val_acc"]) if w100 else "",
            "val_macro_f1_100_pct": _fmt_pct(w100["val_macro_f1"]) if w100 else "",
            "test_acc_100_pct": _fmt_pct(w100["test_acc"]) if w100 else "",
            "test_macro_f1_100_pct": _fmt_pct(w100["test_macro_f1"]) if w100 else "",
            "num_seeds_10pct": len(runs_10),
            "run_ids_10pct": ", ".join(r["run_id"] for r in runs_10),
        }

        if runs_10:
            stats_10pct[mode] = {}
            for key, col in [
                ("val_acc", "val_acc_10_pct"),
                ("val_macro_f1", "val_macro_f1_10_pct"),
                ("test_acc", "test_acc_10_pct"),
                ("test_macro_f1", "test_macro_f1_10_pct"),
            ]:
                vals = [float(r[key]) for r in runs_10 if r[key] is not None]
                if vals:
                    text, mean_v, sd_v = _fmt_mean_sd_pct(vals)
                    row[col] = text
                    stats_10pct[mode][key] = (mean_v, sd_v)
                else:
                    row[col] = ""
        else:
            row["val_acc_10_pct"] = ""
            row["val_macro_f1_10_pct"] = ""
            row["test_acc_10_pct"] = ""
            row["test_macro_f1_10_pct"] = ""

        t14_rows.append(row)

    # Pairwise 3-seed statistical significance checks (|mean_A - mean_B| > max(SD_A, SD_B))
    significance: List[Dict[str, Any]] = []
    sig_notes = [
        "## Pairwise 3-Seed Significance Checks (`|mean_A - mean_B| > max(SD_A, SD_B)`)",
        "",
    ]
    pairs = [
        ("finetune", "supervised_baseline", "Fine-Tuned AE vs Supervised Baseline"),
        ("finetune", "frozen_linear", "Fine-Tuned AE vs Frozen Linear"),
        ("frozen_linear", "supervised_baseline", "Frozen Linear vs Supervised Baseline"),
    ]
    for mode_a, mode_b, pair_name in pairs:
        for metric_key, metric_label in [("val_macro_f1", "VAL Macro-F1"), ("test_macro_f1", "TEST Macro-F1")]:
            stat_a = stats_10pct.get(mode_a, {}).get(metric_key)
            stat_b = stats_10pct.get(mode_b, {}).get(metric_key)
            if stat_a is None or stat_b is None:
                continue
            sig, gap, max_sd = is_significant_3seed(stat_a[0], stat_a[1], stat_b[0], stat_b[1])
            verdict = "REAL DIFFERENCE" if sig else "TIE (within seed noise)"
            significance.append(
                {
                    "pair": pair_name,
                    "metric": metric_key,
                    "mean_a": round(stat_a[0], 4),
                    "sd_a": round(stat_a[1], 4),
                    "mean_b": round(stat_b[0], 4),
                    "sd_b": round(stat_b[1], 4),
                    "gap": round(gap, 4),
                    "max_sd": round(max_sd, 4),
                    "significant": sig,
                    "verdict": verdict,
                }
            )
            sig_notes.append(
                f"- **{pair_name} ({metric_label})**: "
                f"{stat_a[0]*100:.2f}±{stat_a[1]*100:.2f} vs {stat_b[0]*100:.2f}±{stat_b[1]*100:.2f} | "
                f"gap={gap*100:.2f} vs max_SD={max_sd*100:.2f} -> **{verdict}**"
            )

    _write_csv_and_md(
        csv_path=out_dir / "table_1_4.csv",
        md_path=out_dir / "table_1_4.md",
        headers=t14_headers,
        rows=t14_rows,
        title="Table 1.4: Label Efficiency (10% Labels Across 3 Seeds vs. 100% Labels)",
        footer_notes=sig_notes,
    )

    return {
        "num_runs_loaded": len(records),
        "winners_100": {k: v["run_id"] for k, v in winners_100.items()},
        "table_1_3_rows": t13_rows,
        "table_1_4_rows": t14_rows,
        "significance": significance,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aggregate results/runs/*.json into Tables 1.3 and 1.4.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/tables"))
    parser.add_argument(
        "--extra-test-json",
        type=Path,
        default=Path("results/step4a_summary.json"),
        help="Optional summary JSON containing test_results keyed by run_id.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = aggregate_all(
        runs_dir=args.runs_dir,
        out_dir=args.out_dir,
        extra_test_json=args.extra_test_json,
    )
    print(f"[OK] Loaded {summary['num_runs_loaded']} classifier runs.")
    print(f"[OK] 100% winners (by VAL Macro-F1): {summary['winners_100']}")
    print(f"[OK] Wrote tables to {args.out_dir}")


if __name__ == "__main__":
    main()
