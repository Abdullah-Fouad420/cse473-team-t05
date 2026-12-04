from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from src.data.build_splits import compute_train_norm_stats
from src.data.preprocess import process_image


def test_process_image_determinism_and_modes(tmp_path: Path) -> None:
    """RGB, Grayscale (L), and CMYK images must convert deterministically to (64, 64, 3) uint8."""
    cases = [
        ("rgb.jpg", "RGB", (120, 80), (10, 120, 230)),
        ("gray.png", "L", (90, 140), 180),
        ("cmyk.jpg", "CMYK", (100, 100), (20, 40, 60, 10)),
    ]
    for fname, mode, size, color in cases:
        p = tmp_path / fname
        Image.new(mode, size, color).save(p)

        arr1, orig_mode1, err1 = process_image(p, image_size=64)
        arr2, orig_mode2, err2 = process_image(p, image_size=64)

        assert err1 is None and err2 is None
        assert orig_mode1 == mode and orig_mode2 == mode
        assert arr1 is not None and arr2 is not None
        assert arr1.shape == (64, 64, 3)
        assert arr1.dtype == np.uint8
        assert np.array_equal(arr1, arr2), f"Non-deterministic output for {mode}"


def test_process_image_rejects_corrupt_file(tmp_path: Path) -> None:
    """Corrupt/unreadable files must be rejected gracefully instead of crashing."""
    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not-a-valid-jpeg-file")

    arr, orig_mode, err = process_image(bad_file, image_size=64)
    assert arr is None
    assert orig_mode == "ERROR"
    assert err is not None


def test_stratified_splits_zero_overlap_and_exact_shares() -> None:
    """TRAIN/VAL must be disjoint, class-stratified (90/10), and 10% subset strictly inside TRAIN."""
    # 10 classes x 100 images = 1,000 synthetic labels
    labels = np.repeat(np.arange(10), 100)

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    train_idx, val_idx = next(sss_val.split(np.zeros(len(labels)), labels))

    assert len(set(train_idx).intersection(set(val_idx))) == 0
    for c in range(10):
        assert int((labels[train_idx] == c).sum()) == 90
        assert int((labels[val_idx] == c).sum()) == 10

    sss_10 = StratifiedShuffleSplit(n_splits=1, train_size=0.10, random_state=42)
    sub10_rel, _ = next(sss_10.split(np.zeros(len(train_idx)), labels[train_idx]))
    sub10_labels = labels[train_idx][sub10_rel]
    for c in range(10):
        assert int((sub10_labels == c).sum()) == 9


def test_compute_train_norm_stats_exact_math() -> None:
    """Verify per-channel mean/std math on known constant-value images."""
    # 2 images: all 0s and all 255s -> mean = 0.5, std = 0.5 per channel
    img0 = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    img1 = np.full((1, 64, 64, 3), 255, dtype=np.uint8)
    imgs = np.concatenate([img0, img1], axis=0)

    mean, std = compute_train_norm_stats(imgs)
    assert np.allclose(mean, [0.5, 0.5, 0.5], atol=1e-6)
    assert np.allclose(std, [0.5, 0.5, 0.5], atol=1e-6)