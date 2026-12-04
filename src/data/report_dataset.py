import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import yaml


def format_conversion_summary(conv_dict: Dict[str, int]) -> str:
    if not conv_dict:
        return "0"
    parts = [f"{count} {mode}->RGB" for mode, count in sorted(conv_dict.items())]
    return "; ".join(parts)


def generate_table_1_1(
    cfg: dict,
    data: np.lib.npyio.NpzFile,
    audit: dict,
    out_csv: Path,
) -> None:
    """Generate Table 1.1 CSV and print a Markdown preview."""
    train_lbls = data["train_labels"]
    val_lbls = data["val_labels"]
    test_lbls = data["test_labels"]
    train10_lbls = train_lbls[data["train_10pct_indices"]]

    train_conv = audit.get("train_pool", {}).get("per_class_converted", {})
    test_conv = audit.get("test", {}).get("per_class_converted", {})

    rejected_all = audit.get("train_pool", {}).get("rejected", []) + audit.get("test", {}).get("rejected", [])
    rej_by_wnid: Dict[str, list] = {}
    for item in rejected_all:
        rej_by_wnid.setdefault(item["wnid"], []).append(item["reason"])

    rows = []
    totals = {"train": 0, "train_10pct": 0, "val": 0, "test": 0, "rejected": 0}

    for lid in sorted(int(k) for k in cfg["data"]["classes"].keys()):
        meta = cfg["data"]["classes"][lid]
        wnid = meta["wnid"]
        name = meta["name"]

        n_train = int((train_lbls == lid).sum())
        n_train10 = int((train10_lbls == lid).sum())
        n_val = int((val_lbls == lid).sum())
        n_test = int((test_lbls == lid).sum())

        merged_conv = Counter(train_conv.get(wnid, {})) + Counter(test_conv.get(wnid, {}))
        rej_reasons = rej_by_wnid.get(wnid, [])
        rej_str = "0" if not rej_reasons else f"{len(rej_reasons)} ({'; '.join(set(rej_reasons))})"

        totals["train"] += n_train
        totals["train_10pct"] += n_train10
        totals["val"] += n_val
        totals["test"] += n_test
        totals["rejected"] += len(rej_reasons)

        rows.append(
            {
                "label": lid,
                "wnid": wnid,
                "class_name": name,
                "train": n_train,
                "train_10pct": n_train10,
                "val": n_val,
                "test": n_test,
                "converted": format_conversion_summary(dict(merged_conv)),
                "rejected": rej_str,
            }
        )

    rows.append(
        {
            "label": "TOTAL",
            "wnid": "-",
            "class_name": "All 10 classes",
            "train": totals["train"],
            "train_10pct": totals["train_10pct"],
            "val": totals["val"],
            "test": totals["test"],
            "converted": "-",
            "rejected": str(totals["rejected"]),
        }
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["label", "wnid", "class_name", "train", "train_10pct", "val", "test", "converted", "rejected"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved Table 1.1 to {out_csv}\n")
    print("| Label | WordNet ID | Class | TRAIN | TRAIN 10% | VAL | TEST | Converted | Rejected |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['label']} | {r['wnid']} | {r['class_name']} | {r['train']} | "
            f"{r['train_10pct']} | {r['val']} | {r['test']} | {r['converted']} | {r['rejected']} |"
        )


def generate_fig_1(cfg: dict, data: np.lib.npyio.NpzFile, out_png: Path, samples_per_class: int = 5) -> None:
    """Save Fig. 1: 10x5 grid of preprocessed 64x64 TRAIN samples across all 10 classes."""
    train_imgs = data["train_images"]
    train_lbls = data["train_labels"]

    fig, axes = plt.subplots(10, samples_per_class, figsize=(samples_per_class * 1.6, 10 * 1.4))
    for lid in range(10):
        meta = cfg["data"]["classes"][lid]
        idxs = np.where(train_lbls == lid)[0][:samples_per_class]
        for col, idx in enumerate(idxs):
            ax = axes[lid, col]
            ax.imshow(train_imgs[idx])
            ax.axis("off")
            if col == 0:
                ax.set_title(f"{lid}: {meta['name']}", fontsize=9, loc="left", pad=2)

    plt.suptitle("Fig. 1 — Team T05 Preprocessed 64x64 RGB Samples (TRAIN)", fontsize=12, y=0.995)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Fig. 1 to {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Table 1.1 and Fig. 1 from dataset_64x64.npz.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--npz", type=Path, default=Path("data/dataset_64x64.npz"))
    parser.add_argument("--audit", type=Path, default=Path("data/extracted/extraction_audit.json"))
    parser.add_argument("--out-csv", type=Path, default=Path("results/table_1_1_dataset.csv"))
    parser.add_argument("--out-fig", type=Path, default=Path("results/figures/fig1_class_samples.png"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.audit, "r", encoding="utf-8") as f:
        audit = json.load(f)

    data = np.load(args.npz, allow_pickle=False)
    generate_table_1_1(cfg, data, audit, args.out_csv)
    generate_fig_1(cfg, data, args.out_fig)


if __name__ == "__main__":
    main()