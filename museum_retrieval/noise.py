"""Impulse-noise detection and removal.

The noise in the query photos consists of isolated extreme pixels. A median filter removes them, but it also erases
the fine texture of clean photos, so it is only applied where impulses are detected. Detection has to run at the
original resolution: downscaling averages the impulses away.
"""

from __future__ import annotations

import cv2
import numpy as np

IMPULSE_CONTRAST = 40    # grey levels above the maximum (or below the minimum) of the 8 neighbours
NOISY_FRACTION = 0.005   # a photo with a larger fraction of impulses is considered noisy

_RING = np.ones((3, 3), np.uint8)
_RING[1, 1] = 0


def impulse_fraction(img: np.ndarray, contrast: int = IMPULSE_CONTRAST) -> float:
    """Fraction of pixels that stick out from all of their 8 neighbours."""
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    highest = cv2.dilate(grey, _RING).astype(np.int16)
    lowest = cv2.erode(grey, _RING).astype(np.int16)
    grey = grey.astype(np.int16)
    return float(np.mean(np.maximum(grey - highest, lowest - grey) > contrast))


def denoise(img: np.ndarray) -> np.ndarray:
    """Apply a 3x3 median twice to noisy photos and return clean ones untouched."""
    if impulse_fraction(img) <= NOISY_FRACTION:
        return img
    return cv2.medianBlur(cv2.medianBlur(img, 3), 3)
