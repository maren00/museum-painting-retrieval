"""Image loading, folder layout and prediction files."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

UNKNOWN = -1


@dataclass(frozen=True)
class QuerySet:
    """A folder of annotated query photos.

    ``on_wall`` says whether the wall is visible, i.e. whether the paintings have to be located before describing them.
    """

    name: str
    description: str
    on_wall: bool


QUERY_SETS = {
    q.name: q
    for q in (
        QuerySet("cropped", "cropped paintings, changing light", False),
        QuerySet("wall", "one painting on a wall", True),
        QuerySet("augmented", "cropped paintings with noise or hue changes", False),
        QuerySet("multi", "one or two paintings on a wall, noise and hue changes", True),
        QuerySet("open_set", "as 'multi', plus paintings that are not in the museum", True),
    )
}


def image_id(path) -> int:
    """``bbdd_00120.jpg`` -> 120, ``00007.jpg`` -> 7."""
    return int(Path(path).stem.split("_")[-1])


def image_paths(folder, pattern: str = "*.jpg") -> list[Path]:
    paths = sorted(Path(folder).glob(pattern), key=image_id)
    if not paths:
        raise FileNotFoundError(f"no '{pattern}' images in {folder}")
    return paths


def read_image(path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise OSError(f"could not read {path}")
    return img


def read_mask(path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise OSError(f"could not read {path}")
    return mask > 0


def resize_max(img: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Shrink an image so that its longest side is at most ``max_side``; never enlarge it."""
    scale = max_side / max(img.shape[:2])
    if scale >= 1:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def crop_to_mask(img: np.ndarray, mask: np.ndarray, max_side: int = 512) -> np.ndarray:
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return resize_max(img[y:y + h, x:x + w], max_side)


def load_ground_truth(folder) -> list[list[int]]:
    """One list of painting ids per photo, left to right; ``[-1]`` marks a photo that is not in the museum.

    The file is a pickle: only open files you trust.
    """
    with open(Path(folder) / "gt_corresps.pkl", "rb") as f:
        return [[int(i) for i in photo] for photo in pickle.load(f)]
