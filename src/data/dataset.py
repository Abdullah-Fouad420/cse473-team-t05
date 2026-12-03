from typing import Dict, Tuple
from torch.utils.data import DataLoader


def get_dataloaders(
    cfg: dict,
    label_fraction: float = 1.0,
    batch_size: int = 128,
    augment_train: bool = False,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """
    Returns {"train": DataLoader, "val": DataLoader, "test": DataLoader}.
    Each batch yields:
        images: FloatTensor of shape (B, 3, 64, 64), normalized using TRAIN stats.
        labels: LongTensor of shape (B,) with values in [0..9].
    """
    raise NotImplementedError("Implemented in Phase 1.3")