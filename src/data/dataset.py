import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ImageNetSubsetDataset(Dataset):
    """In-memory 64x64 RGB dataset loaded from dataset_64x64.npz."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: Optional[transforms.Compose] = None,
    ):
        self.images = images  # (N, 64, 64, 3), uint8
        self.labels = labels  # (N,), int64
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Convert (H, W, C) uint8 -> (C, H, W) float32 in [0, 1]
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float().div_(255.0)
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label


def load_norm_stats(stats_path: Path) -> Tuple[list, list]:
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)
    return stats["mean"], stats["std"]


def build_transforms(
    image_size: int,
    augment: bool,
    normalize: bool,
    mean: Optional[list] = None,
    std: Optional[list] = None,
) -> Optional[transforms.Compose]:
    ops = []
    if augment:
        # Shared augmentation across ALL classifiers for strict protocol parity
        ops.extend([
            transforms.RandomCrop(image_size, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(p=0.5),
        ])
    if normalize:
        if mean is None or std is None:
            raise ValueError("mean and std must be provided when normalize=True")
        ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops) if ops else None


def get_dataloaders(
    cfg: dict,
    label_fraction: float = 1.0,
    batch_size: int = 128,
    augment_train: bool = False,
    normalize: bool = True,
    seed: int = 42,
    num_workers: int = 2,
) -> Dict[str, DataLoader]:
    """
    Returns {"train": DataLoader, "val": DataLoader, "test": DataLoader}.
    - label_fraction=1.0 uses full TRAIN; label_fraction=0.1 uses the fixed stratified 10% subset.
    - normalize=True applies TRAIN-only stats from configs/norm_stats.json.
    """
    npz_path = Path(cfg["data"]["dataset_npz_path"])
    stats_path = Path(cfg["data"]["stats_path"])
    image_size = int(cfg["data"]["image_size"])

    data = np.load(npz_path, allow_pickle=False)
    train_imgs = data["train_images"]
    train_lbls = data["train_labels"]

    if abs(label_fraction - 0.1) < 1e-6:
        idx_10 = data["train_10pct_indices"]
        train_imgs = train_imgs[idx_10]
        train_lbls = train_lbls[idx_10]
    elif abs(label_fraction - 1.0) > 1e-6:
        raise ValueError(f"Only label_fraction 1.0 or 0.1 is supported, got {label_fraction}")

    mean, std = load_norm_stats(stats_path) if normalize else (None, None)

    train_tf = build_transforms(image_size, augment=augment_train, normalize=normalize, mean=mean, std=std)
    eval_tf = build_transforms(image_size, augment=False, normalize=normalize, mean=mean, std=std)

    train_ds = ImageNetSubsetDataset(train_imgs, train_lbls, transform=train_tf)
    val_ds = ImageNetSubsetDataset(data["val_images"], data["val_labels"], transform=eval_tf)
    test_ds = ImageNetSubsetDataset(data["test_images"], data["test_labels"], transform=eval_tf)

    generator = torch.Generator().manual_seed(seed)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }