import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import yaml

from src.data.preprocess import process_image

# Add any filenames you explicitly exclude here so re-runs stay reproducible
BLOCKLIST_FILENAMES: Set[str] = set()


def load_team_classes(config_path: Path) -> Tuple[Dict[str, int], Dict[int, str], int]:
    """Read Team T05 WordNet ID -> label_id mapping and image_size from base.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    wnid_to_label: Dict[str, int] = {}
    label_to_name: Dict[int, str] = {}
    for label_id, info in cfg["data"]["classes"].items():
        lid = int(label_id)
        wnid_to_label[info["wnid"]] = lid
        label_to_name[lid] = info["name"]

    image_size = int(cfg["data"]["image_size"])
    return wnid_to_label, label_to_name, image_size


def parse_kaggle_val_labels(val_csv_path: Path, target_wnids: Set[str]) -> Dict[str, str]:
    """
    Parse Kaggle's LOC_val_solution.csv -> {image_id: wnid} for our 10 classes only.
    Format: ImageId,PredictionString (first token of PredictionString is the wnid).
    """
    val_map: Dict[str, str] = {}
    with open(val_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row["ImageId"].strip()
            wnid = row["PredictionString"].strip().split()[0]
            if wnid in target_wnids:
                val_map[img_id] = wnid
    return val_map


def extract_split(
    file_entries: List[Tuple[Path, int, str]],
    image_size: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict]:
    """Process a sorted list of (path, label, wnid) into uint8 arrays + audit counters."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    filenames: List[str] = []

    audit = {
        "per_class_kept": defaultdict(int),
        "per_class_converted": defaultdict(lambda: defaultdict(int)),
        "rejected": [],
    }

    for path, label, wnid in file_entries:
        fname = path.name
        if fname in BLOCKLIST_FILENAMES:
            audit["rejected"].append({"file": fname, "wnid": wnid, "reason": "blocklisted"})
            continue

        arr, orig_mode, reject_reason = process_image(path, image_size=image_size)
        if reject_reason is not None:
            audit["rejected"].append({"file": fname, "wnid": wnid, "reason": reject_reason})
            continue

        images.append(arr)
        labels.append(label)
        filenames.append(fname)
        audit["per_class_kept"][wnid] += 1

        if orig_mode != "RGB":
            audit["per_class_converted"][wnid][orig_mode] += 1

    images_arr = np.stack(images, axis=0)  # (N, 64, 64, 3), uint8
    labels_arr = np.asarray(labels, dtype=np.int64)  # (N,)

    # Convert defaultdicts to plain dicts for clean JSON serialization
    clean_audit = {
        "per_class_kept": dict(audit["per_class_kept"]),
        "per_class_converted": {k: dict(v) for k, v in audit["per_class_converted"].items()},
        "rejected": audit["rejected"],
    }
    return images_arr, labels_arr, filenames, clean_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Team T05 10-class 64x64 ImageNet subset.")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument(
        "--imagenet-root",
        type=Path,
        required=True,
        help="Path to Kaggle input root containing ILSVRC/ and LOC_val_solution.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/extracted"))
    args = parser.parse_args()

    wnid_to_label, label_to_name, image_size = load_team_classes(args.config)
    target_wnids = set(wnid_to_label.keys())

    # 1. Collect TRAIN+VAL raw files (sorted by label, then alphabetically by filename)
    train_root = args.imagenet_root / "ILSVRC" / "Data" / "CLS-LOC" / "train"
    train_entries: List[Tuple[Path, int, str]] = []
    for wnid, label in sorted(wnid_to_label.items(), key=lambda kv: kv[1]):
        class_dir = train_root / wnid
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for img_path in sorted(class_dir.iterdir(), key=lambda p: p.name):
            if img_path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                train_entries.append((img_path, label, wnid))

    # 2. Collect official VAL -> our TEST files (sorted by filename)
    val_root = args.imagenet_root / "ILSVRC" / "Data" / "CLS-LOC" / "val"
    val_csv = args.imagenet_root / "LOC_val_solution.csv"
    val_map = parse_kaggle_val_labels(val_csv, target_wnids)

    test_entries: List[Tuple[Path, int, str]] = []
    for img_id in sorted(val_map.keys()):
        wnid = val_map[img_id]
        img_path = val_root / f"{img_id}.JPEG"
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing official val image: {img_path}")
        test_entries.append((img_path, wnid_to_label[wnid], wnid))

    print(f"Found {len(train_entries)} raw train-pool images and {len(test_entries)} raw TEST images.")

    train_imgs, train_lbls, train_fnames, train_audit = extract_split(train_entries, image_size)
    test_imgs, test_lbls, test_fnames, test_audit = extract_split(test_entries, image_size)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.output_dir / "raw_10class_64x64.npz"
    np.savez(
        out_npz,
        train_pool_images=train_imgs,
        train_pool_labels=train_lbls,
        train_pool_filenames=np.asarray(train_fnames),
        test_images=test_imgs,
        test_labels=test_lbls,
        test_filenames=np.asarray(test_fnames),
    )

    audit_path = args.output_dir / "extraction_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "preprocessing": "exif_transpose -> RGB -> center_crop_square -> Lanczos 64x64",
                "train_pool": train_audit,
                "test": test_audit,
            },
            f,
            indent=2,
        )

    size_mb = out_npz.stat().st_size / (1024 * 1024)
    print(f"Saved {out_npz} ({size_mb:.1f} MB) and audit log {audit_path}.")


if __name__ == "__main__":
    main()