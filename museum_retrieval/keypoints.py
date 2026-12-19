"""Local features (SIFT, RootSIFT, ORB) and their on-disk cache for the museum images."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Features:
    xy: np.ndarray      # N x 2, pixels of the image they were extracted from
    desc: np.ndarray    # N x D


@dataclass(frozen=True)
class FeatureType:
    detector: str
    norm: int
    distance_dtype: int
    ratio: float            # threshold of the ratio test
    root: bool = False
    params: dict = field(default_factory=dict)


# The SIFT contrast threshold is half of OpenCV's default: dark, flat paintings would keep almost no keypoints otherwise.
_SIFT = dict(nfeatures=2000, contrastThreshold=0.02)
_ORB = dict(nfeatures=3000, scaleFactor=1.2, nlevels=8, fastThreshold=10)

FEATURE_TYPES = {
    "sift": FeatureType("sift", cv2.NORM_L2, cv2.CV_32F, 0.75, params=_SIFT),
    "rootsift": FeatureType("sift", cv2.NORM_L2, cv2.CV_32F, 0.75, root=True, params=_SIFT),
    "orb": FeatureType("orb", cv2.NORM_HAMMING, cv2.CV_32S, 0.8, params=_ORB),
}


def root_sift(desc: np.ndarray) -> np.ndarray:
    """L1-normalise and take the square root, so that L2 distances behave like the Hellinger kernel."""
    return np.sqrt(desc / (np.abs(desc).sum(1, keepdims=True) + 1e-7)).astype(np.float32)


def _detect(img: np.ndarray, kind: FeatureType) -> Features:
    create = cv2.SIFT_create if kind.detector == "sift" else cv2.ORB_create
    keypoints, desc = create(**kind.params).detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    if desc is None or len(keypoints) == 0:
        size, dtype = (128, np.float32) if kind.detector == "sift" else (32, np.uint8)
        return Features(np.zeros((0, 2), np.float32), np.zeros((0, size), dtype))
    return Features(np.float32([k.pt for k in keypoints]), desc)


def _finish(features: Features, kind: FeatureType) -> Features:
    return Features(features.xy, root_sift(features.desc)) if kind.root else features


def extract(img: np.ndarray, method: str) -> Features:
    kind = FEATURE_TYPES[method]
    return _finish(_detect(img, kind), kind)


def museum_features(
    ids: Sequence[int], load: Callable[[int], np.ndarray], method: str, cache_dir: Path, tag: str
) -> list[Features]:
    """Features of every museum image. ``load(i)`` returns the prepared i-th image.

    The raw detector output is cached, so RootSIFT reuses the SIFT file. ``tag`` identifies the preprocessing.
    """
    kind = FEATURE_TYPES[method]
    params = "_".join(f"{k}{v}" for k, v in kind.params.items())
    cache = Path(cache_dir) / f"museum_{kind.detector}_{tag}_{params}.npz"
    features = None
    if cache.exists():
        with np.load(cache) as z:
            if np.array_equal(z["ids"], ids):
                cuts, xy, desc = z["offsets"], z["xy"], z["desc"]
                features = [Features(xy[a:b], desc[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    if features is None:
        features = [_detect(load(i), kind) for i in range(len(ids))]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache,
            ids=np.asarray(ids),
            offsets=np.cumsum([0] + [len(f.xy) for f in features]),
            xy=np.vstack([f.xy for f in features]),
            desc=np.vstack([f.desc for f in features]),
        )
    return [_finish(f, kind) for f in features]
