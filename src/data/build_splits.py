import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml
from sklearn.model_selection import StratifiedShuffleSplit


def compute_train_norm_stats(train_images: np.ndarray, chunk_size: int = 1000) -> Tuple[List[float], List[float]]:
    """
    Compute per-channel (R, G, B) mean and std strictly on TRAIN images in [0, 1].
    Uses chunked float64 two-pass accumulation to avoid float32 precision loss and RAM spikes.
    """
    n_imgs, h, w, c = train_images.shape
    total_pixels = n_imgs * h * w

    # Pass 1: exact mean
    channel_sum = np.zeros(c, dtype=np.float64)
    for start in range(0, n_imgs, chunk_size):
        chunk = train_images[start : start + chunk_size].astype(np.float64) / 255.0
        channel_sum += chunk.sum(axis=(0, 1, 2))
    mean = channel_sum / total_pixels

    # Pass 2: exact variance
    sq_diff_sum = np.zeros(c, dtype=np.float64)
    for start in range(0, n_imgs, chunk_size):
        chunk = train_images[start : start + chunk_size].astype(np.float64) / 255.0
        sq_diff_sum += ((chunk - mean) ** 2).sum(axis=(0, 1, 2))
    std = np.sqrt(sq_diff_sum / total_pixels)

    return [round(float(x), 6) for x in mean], [round(float(x), 6) for x in std]


def write_split_csv(
    out_path: Path,
    filenames: np.ndarray,
    labels: np.ndarray,
    label_to_meta: Dict[int, Dict[str, str]],
) -> None:
    """Write a deterministic split index CSV: index,filename,label,wnid,class_name."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "filename", "label", "wnid", "class_name"])
        for idx, (fname, lbl) in enumerate(zip(filenames, labels)):
            lid = int(lbl)
            meta = label_to_meta[lid]
            writer.writerow([idx, str(fname), lid, meta["wnid"], meta["name"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stratified splits, norm stats, and dataset_64x64.npz.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--raw-npz", type=Path, default=Path("data/extracted/raw_10class_64x64.npz"))
    parser.add_argument("--output-npz", type=Path, default=Path("data/dataset_64x64.npz"))
    parser.add_argument("--splits-dir", type=Path, default=Path("configs/splits"))
    parser.add_argument("--stats-path", type=Path, default=Path("configs/norm_stats.json"))
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    val_frac = float(cfg["data"]["val_fraction"])
    low_label_frac = float(cfg["data"]["low_label_fraction"])
    label_to_meta = {int(k): v for k, v in cfg["data"]["classes"].items()}

    raw = np.load(args.raw_npz, allow_pickle=False)
    pool_imgs = raw["train_pool_images"]
    pool_lbls = raw["train_pool_labels"]
    pool_fnames = raw["train_pool_filenames"]

    test_imgs = raw["test_images"]
    test_lbls = raw["test_labels"]
    test_fnames = raw["test_filenames"]

    # 1. Stratified TRAIN (90%) / VAL (10%) split
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(sss_val.split(np.zeros(len(pool_lbls)), pool_lbls))
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)

    train_imgs, train_lbls, train_fnames = pool_imgs[train_idx], pool_lbls[train_idx], pool_fnames[train_idx]
    val_imgs, val_lbls, val_fnames = pool_imgs[val_idx], pool_lbls[val_idx], pool_fnames[val_idx]

    # 2. Fixed-seed stratified 10% subset of TRAIN (indices into train_imgs)
    sss_10 = StratifiedShuffleSplit(n_splits=1, train_size=low_label_frac, random_state=seed)
    train_10pct_idx, _ = next(sss_10.split(np.zeros(len(train_lbls)), train_lbls))
    train_10pct_idx = np.sort(train_10pct_idx)

    # 3. Compute TRAIN-only normalization stats (ZERO VAL/TEST leakage)
    mean, std = compute_train_norm_stats(train_imgs)
    args.stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "computed_on": "TRAIN_ONLY",
                "seed": seed,
                "num_train_images": int(len(train_imgs)),
                "mean": mean,
                "std": std,
            },
            f,
            indent=2,
        )

    # 4. Save index CSVs (commit these to GitHub)
    write_split_csv(args.splits_dir / "train.csv", train_fnames, train_lbls, label_to_meta)
    write_split_csv(args.splits_dir / "val.csv", val_fnames, val_lbls, label_to_meta)
    write_split_csv(args.splits_dir / "test.csv", test_fnames, test_lbls, label_to_meta)
    write_split_csv(
        args.splits_dir / "train_10pct.csv",
        train_fnames[train_10pct_idx],
        train_lbls[train_10pct_idx],
        label_to_meta,
    )

    # 5. Pack single uncompressed dataset_64x64.npz for fast Drive -> Colab RAM loading
    args.output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output_npz,
        train_images=train_imgs,
        train_labels=train_lbls,
        val_images=val_imgs,
        val_labels=val_lbls,
        test_images=test_imgs,
        test_labels=test_lbls,
        train_10pct_indices=train_10pct_idx,
    )

    size_mb = args.output_npz.stat().st_size / (1024 * 1024)
    print(f"TRAIN: {len(train_imgs)} | TRAIN 10%: {len(train_10pct_idx)} | VAL: {len(val_imgs)} | TEST: {len(test_imgs)}")
    print(f"TRAIN-only stats -> mean={mean}, std={std}")
    print(f"Saved {args.output_npz} ({size_mb:.1f} MB) and split CSVs in {args.splits_dir}/")


if __name__ == "__main__":
    main()