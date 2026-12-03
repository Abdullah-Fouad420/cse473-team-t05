from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import Image, ImageOps


def center_crop_square(img: Image.Image) -> Image.Image:
    """Crop the largest centered square from a PIL image."""
    width, height = img.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return img.crop((left, top, left + side, top + side))


def process_image(
    path: Path,
    image_size: int = 64,
) -> Tuple[Optional[np.ndarray], str, Optional[str]]:
    """
    Deterministically load, convert to RGB, center-crop, and resize an image.

    Returns:
        arr: uint8 numpy array of shape (image_size, image_size, 3), or None if rejected.
        orig_mode: original PIL color mode (e.g. 'RGB', 'L', 'CMYK', 'RGBA', 'P') or 'ERROR'.
        reject_reason: None if accepted, else a short reason string.
    """
    try:
        with Image.open(path) as img:
            # Respect EXIF rotation tags if any exist, then record original mode
            img = ImageOps.exif_transpose(img)
            orig_mode = img.mode

            if orig_mode != "RGB":
                img = img.convert("RGB")

            img = center_crop_square(img)
            img = img.resize((image_size, image_size), resample=Image.Resampling.LANCZOS)
            arr = np.asarray(img, dtype=np.uint8)

            if arr.shape != (image_size, image_size, 3):
                return None, orig_mode, f"unexpected_shape:{arr.shape}"

            return arr, orig_mode, None
    except Exception as exc:
        return None, "ERROR", f"{type(exc).__name__}: {exc}"