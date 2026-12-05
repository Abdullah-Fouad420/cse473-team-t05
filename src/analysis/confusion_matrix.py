"""Best non-pretrained TEST confusion matrix & confused-pair diagnostics (CSE473 M1, Step 4B — Habib).

Protocol rules enforced:
  * Selects the best non-pretrained classifier strictly by highest VAL Macro-F1,
    explicitly excluding Classifier 4 (pretrained ResNet-18, whose VAL is leaked).
  * Runs ONE final TEST evaluation on that winning checkpoint to build Fig. 5.
  * Identifies the most confused class pair (both symmetric pair sum and directed max)
    and exports visual misclassified TEST examples for error analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.analysis.aggregate_tables import (
    compute_macro_f1,
    compute_top1_accuracy,
    load_classifier_runs,
)

DEFAULT_T05_CLASSES: List[str] = [
    "box turtle",
    "peacock",
    "Leonberg",
    "Newfoundland",
    "howler monkey",
    "fire engine",
    "milk can",
    "snowplow",
    "toilet seat",
    "geyser",
]


def select_best_non_pretrained(
    runs_dir: Path,
    extra_test_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Select the single best non-pretrained classifier by highest VAL Macro-F1."""
    records = load_classifier_runs(Path(runs_dir), extra_test_json=extra_test_json)
    eligible = [
        r for r in records
        if r["status"] == "completed"
        and r["mode"] != "pretrained_resnet18"
        and not r["val_leaked"]
        and r["val_macro_f1"] is not None
    ]
    if not eligible:
        raise ValueError(f"No completed non-pretrained classifier runs found in {runs_dir}")
    return max(eligible, key=lambda r: float(r["val_macro_f1"]))


def build_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    num_classes: int = 10,
) -> List[List[int]]:
    """Build C x C confusion matrix where rows=true class and cols=predicted class."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for yt_raw, yp_raw in zip(y_true, y_pred):
        yt = int(yt_raw)
        yp = int(yp_raw)
        if not (0 <= yt < num_classes) or not (0 <= yp < num_classes):
            raise ValueError(f"Label out of range [0, {num_classes - 1}]: yt={yt}, yp={yp}")
        cm[yt][yp] += 1
    return cm


def find_most_confused_pair(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str] = DEFAULT_T05_CLASSES,
) -> Dict[str, Any]:
    """Find the most confused off-diagonal class pair (both symmetric and directed)."""
    n = len(cm)
    if n < 2 or len(class_names) != n:
        raise ValueError(f"Matrix size ({n}) must match class_names ({len(class_names)}) and be >= 2.")

    best_sym = (-1, 0, 1)  # (total_errors, i, j)
    best_dir = (-1, 0, 1)  # (count, true_i, pred_j)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            val = int(cm[i][j])
            if val > best_dir[0]:
                best_dir = (val, i, j)
            if i < j:
                sym = int(cm[i][j]) + int(cm[j][i])
                if sym > best_sym[0]:
                    best_sym = (sym, i, j)

    sym_total, i_s, j_s = best_sym
    dir_count, i_d, j_d = best_dir

    per_class_recall = {}
    for i in range(n):
        row_sum = sum(int(v) for v in cm[i])
        per_class_recall[class_names[i]] = round((int(cm[i][i]) / row_sum) if row_sum > 0 else 0.0, 4)

    return {
        "symmetric_pair": {
            "class_a": i_s,
            "class_b": j_s,
            "name_a": class_names[i_s],
            "name_b": class_names[j_s],
            "a_predicted_as_b": int(cm[i_s][j_s]),
            "b_predicted_as_a": int(cm[j_s][i_s]),
            "total_mutual_errors": int(sym_total),
        },
        "directed_top_error": {
            "true_class": i_d,
            "pred_class": j_d,
            "true_name": class_names[i_d],
            "pred_name": class_names[j_d],
            "count": int(dir_count),
        },
        "per_class_recall": per_class_recall,
    }


def load_class_names_from_cfg(cfg: Dict[str, Any]) -> List[str]:
    classes_cfg = cfg.get("data", {}).get("classes")
    if isinstance(classes_cfg, dict) and classes_cfg:
        return [str(classes_cfg[k]["name"]) for k in sorted(classes_cfg.keys(), key=lambda x: int(x))]
    return list(DEFAULT_T05_CLASSES)


def evaluate_checkpoint_on_test(
    ckpt_path: Path,
    config_path: Path = Path("configs/base.yaml"),
    data_path: Optional[Path] = None,
    batch_size: int = 128,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one TEST pass on a finalized non-pretrained checkpoint and collect predictions."""
    import numpy as np
    import torch
    import yaml

    from src.data.dataset import ImageNetSubsetDataset, build_transforms
    from src.eval_checkpoint import build_model_from_checkpoint

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if data_path is not None:
        cfg["data"]["dataset_npz_path"] = str(data_path)

    class_names = load_class_names_from_cfg(cfg)
    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    model, model_type = build_model_from_checkpoint(ckpt)
    if model_type == "pretrained_resnet18" or model_type == "resnet18":
        raise ValueError("Pretrained ResNet-18 must NOT be used for Fig. 5 (non-pretrained best classifier).")
    model = model.to(torch_device)
    model.eval()

    extra = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}
    use_norm = bool(extra.get("normalize", False))
    mean = std = None
    if use_norm:
        with open(Path(cfg["data"]["stats_path"]), "r", encoding="utf-8") as f:
            stats = json.load(f)
        mean, std = stats["mean"], stats["std"]

    npz_path = Path(cfg["data"]["dataset_npz_path"])
    with np.load(npz_path, allow_pickle=False) as data:
        test_images = np.array(data["test_images"])
        test_labels = np.array(data["test_labels"], dtype=np.int64)

    tf = build_transforms(int(cfg["data"]["image_size"]), augment=False, normalize=use_norm, mean=mean, std=std)
    test_ds = ImageNetSubsetDataset(test_images, test_labels, transform=tf)
    loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    preds_all: List[int] = []
    confs_all: List[float] = []
    with torch.no_grad():
        for bx, _ in loader:
            logits = model(bx.to(torch_device))
            probs = torch.softmax(logits, dim=1)
            max_p, pred_cls = probs.max(dim=1)
            preds_all.extend(pred_cls.cpu().tolist())
            confs_all.extend(max_p.cpu().tolist())

    y_true = test_labels.tolist()
    y_pred = preds_all
    cm = build_confusion_matrix(y_true, y_pred, num_classes=len(class_names))
    acc = compute_top1_accuracy(y_true, y_pred)
    macro_f1, per_class_f1 = compute_macro_f1(y_true, y_pred, num_classes=len(class_names))
    pair_info = find_most_confused_pair(cm, class_names)

    return {
        "class_names": class_names,
        "test_images": test_images,
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confs_all,
        "confusion_matrix": cm,
        "test_acc": acc,
        "test_macro_f1": macro_f1,
        "per_class_f1": {class_names[k]: round(v, 4) for k, v in per_class_f1.items()},
        "confused_pair": pair_info,
    }


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    out_path: Path,
    title: str,
    confused_pair: Optional[Dict[str, Any]] = None,
) -> None:
    """Render publication-quality 300-DPI confusion matrix (Fig. 5)."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np

    mat = np.array(cm, dtype=np.int64)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="TEST image count")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"{i}: {name}" for i, name in enumerate(class_names)], rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels([f"{i}: {name}" for i, name in enumerate(class_names)], fontsize=9)
    ax.set_xlabel("Predicted class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True class", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    thresh = mat.max() / 2.0 if mat.size else 0
    for i in range(n):
        for j in range(n):
            val = int(mat[i, j])
            if val > 0 or i == j:
                color = "white" if val > thresh else "#1f2937"
                weight = "bold" if i == j else "normal"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9, fontweight=weight)

    # Highlight diagonal and most confused pair cells cleanly
    if confused_pair and "symmetric_pair" in confused_pair:
        sp = confused_pair["symmetric_pair"]
        a, b = int(sp["class_a"]), int(sp["class_b"])
        for r, c in [(a, b), (b, a)]:
            rect = patches.Rectangle((c - 0.5, r - 0.5), 1.0, 1.0, linewidth=2.5, edgecolor="#d97706", facecolor="none")
            ax.add_patch(rect)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confused_pair_examples(
    test_images: Any,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float],
    confused_pair: Dict[str, Any],
    out_path: Path,
    max_per_dir: int = 5,
) -> Dict[str, List[int]]:
    """Save visual examples of the most confused class pair on TEST for report discussion."""
    import matplotlib.pyplot as plt

    sp = confused_pair["symmetric_pair"]
    cls_a, cls_b = int(sp["class_a"]), int(sp["class_b"])
    name_a, name_b = sp["name_a"], sp["name_b"]

    idx_a_as_b = [idx for idx, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt == cls_a and yp == cls_b]
    idx_b_as_a = [idx for idx, (yt, yp) in enumerate(zip(y_true, y_pred)) if yt == cls_b and yp == cls_a]
    idx_a_as_b.sort(key=lambda idx: confidences[idx], reverse=True)
    idx_b_as_a.sort(key=lambda idx: confidences[idx], reverse=True)

    sel_ab = idx_a_as_b[:max_per_dir]
    sel_ba = idx_b_as_a[:max_per_dir]
    cols = max(len(sel_ab), len(sel_ba), 1)

    fig, axes = plt.subplots(2, cols, figsize=(2.6 * cols, 5.6))
    if cols == 1:
        axes = [[axes[0]], [axes[1]]]

    rows_meta = [
        (sel_ab, f"True: {name_a}\nPred: {name_b} ({len(idx_a_as_b)})"),
        (sel_ba, f"True: {name_b}\nPred: {name_a} ({len(idx_b_as_a)})"),
    ]
    for r, (indices, row_title) in enumerate(rows_meta):
        for c in range(cols):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(indices):
                idx = indices[c]
                ax.imshow(test_images[idx])
                ax.set_title(f"idx={idx} (p={confidences[idx]:.2f})", fontsize=8)
            if c == 0:
                ax.text(-0.10, 0.5, row_title, transform=ax.transAxes, rotation=90, va="center", ha="right", fontsize=8.5, fontweight="bold")

    fig.suptitle(f"Most Confused Pair on TEST: {name_a} vs. {name_b}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0.04, 0.0, 1.0, 0.92])
    fig.subplots_adjust(hspace=0.35)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"a_as_b_indices": idx_a_as_b, "b_as_a_indices": idx_b_as_a}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Fig. 5 (TEST Confusion Matrix) for best non-pretrained classifier.")
    parser.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override checkpoint path; otherwise auto-selected from runs-dir.")
    parser.add_argument("--fig-out", type=Path, default=Path("results/figures/fig5_confusion_matrix.png"))
    parser.add_argument("--pair-fig-out", type=Path, default=Path("results/figures/fig5b_confused_pair.png"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/step4b_confusion_summary.json"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    winner = select_best_non_pretrained(args.runs_dir)
    ckpt_path = args.checkpoint or Path(str(winner["best_checkpoint"]))
    print(
        f"[OK] Selected best non-pretrained classifier: {winner['run_id']} "
        f"(mode={winner['mode']}, VAL Macro-F1={winner['val_macro_f1']:.4f})"
    )

    res = evaluate_checkpoint_on_test(
        ckpt_path=ckpt_path,
        config_path=args.config,
        data_path=args.data,
        batch_size=args.batch_size,
        device=args.device,
    )
    title = (
        f"Fig. 5: TEST Confusion Matrix — {winner['run_id']}\n"
        f"TEST Top-1 Acc = {res['test_acc']*100:.2f}% | TEST Macro-F1 = {res['test_macro_f1']*100:.2f}%"
    )
    plot_confusion_matrix(
        cm=res["confusion_matrix"],
        class_names=res["class_names"],
        out_path=args.fig_out,
        title=title,
        confused_pair=res["confused_pair"],
    )
    pair_indices = plot_confused_pair_examples(
        test_images=res["test_images"],
        y_true=res["y_true"],
        y_pred=res["y_pred"],
        confidences=res["confidences"],
        confused_pair=res["confused_pair"],
        out_path=args.pair_fig_out,
    )

    summary = {
        "selected_run_id": winner["run_id"],
        "selected_mode": winner["mode"],
        "val_macro_f1": winner["val_macro_f1"],
        "test_top1_accuracy": round(res["test_acc"], 4),
        "test_macro_f1": round(res["test_macro_f1"], 4),
        "per_class_f1": res["per_class_f1"],
        "confusion_matrix": res["confusion_matrix"],
        "confused_pair": res["confused_pair"],
        "misclassified_pair_indices": pair_indices,
        "fig_path": str(args.fig_out),
        "pair_fig_path": str(args.pair_fig_out),
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Saved Fig. 5 to {args.fig_out}")
    print(f"[OK] Most confused symmetric pair: {res['confused_pair']['symmetric_pair']}")


if __name__ == "__main__":
    main()
