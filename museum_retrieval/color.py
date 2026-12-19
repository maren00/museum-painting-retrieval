"""Colour descriptors: global 1D histograms and spatial pyramids of 3D histograms."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

EPS = 1e-10


def normalise_light(img: np.ndarray) -> np.ndarray:
    """Scale every channel to mean 128 (grey-world). This cancels a per-channel gain of the illumination."""
    f = img.astype(np.float32)
    return np.clip(f * (128 / (f.reshape(-1, 3).mean(0) + EPS)), 0, 255).astype(np.uint8)


class ChannelHistogram:
    """Concatenated 1D histograms of the HSV channels. It knows which colours there are, not where they are."""

    metric = "chi2"

    def __init__(self, bins: int = 16):
        self.bins = bins

    def __call__(self, img: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(normalise_light(img), cv2.COLOR_BGR2HSV)
        hists = []
        for channel, upper in enumerate((180, 256, 256)):    # OpenCV stores hue in [0, 180)
            h = cv2.calcHist([hsv], [channel], None, [self.bins], [0, upper]).ravel()
            hists.append(h / (h.sum() + EPS))
        return np.concatenate(hists).astype(np.float32)


class ColorPyramid:
    """3D YCrCb histograms over a spatial pyramid, compared with the Hellinger kernel.

    * The outer ``margin`` is ignored, which makes the grid robust to imperfect crops.
    * Bins have equal width over the range each channel really uses in the museum images (0.5-99.5 percentile). With
      bins over [0, 255], nearly all Cr and Cb values would fall in two or three of them.
    * Level ``n`` is an n x n grid. Finer levels weigh more.
    """

    metric = "hellinger"

    def __init__(
        self,
        museum_images: Sequence[np.ndarray],
        bins: tuple[int, int, int] = (6, 12, 12),
        levels: tuple[int, ...] = (1, 2, 4, 8),
        weights: tuple[float, ...] = (1, 2, 4, 8),
        margin: float = 0.05,
    ):
        self.bins, self.levels, self.margin = bins, levels, margin
        self.weights = np.asarray(weights, float) / np.sum(weights)
        self._luts = self._fit_bins(museum_images)

    def _prepare(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        dy, dx = int(self.margin * h), int(self.margin * w)
        return cv2.cvtColor(normalise_light(img[dy:h - dy, dx:w - dx]), cv2.COLOR_BGR2YCrCb)

    def _fit_bins(self, images) -> list[np.ndarray]:
        """One 256-entry lookup table (pixel value -> bin) per channel."""
        pixels = np.concatenate([self._prepare(x).reshape(-1, 3) for x in images])
        sample = np.random.default_rng(0).choice(len(pixels), min(300_000, len(pixels)), replace=False)
        pixels = pixels[sample].astype(np.float64)
        luts = []
        for channel, n in enumerate(self.bins):
            low, high = np.percentile(pixels[:, channel], [0.5, 99.5])
            inner_edges = np.linspace(low, high, n + 1)[1:-1]
            luts.append(np.clip(np.searchsorted(inner_edges, np.arange(256), side="right"), 0, n - 1))
        return luts

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = self._prepare(img)
        _, n1, n2 = self.bins
        idx = self._luts[0][x[..., 0]] * n1 * n2 + self._luts[1][x[..., 1]] * n2 + self._luts[2][x[..., 2]]
        h, w = idx.shape
        n_bins = int(np.prod(self.bins))
        out = []
        for n, weight in zip(self.levels, self.weights):
            ys, xs = np.linspace(0, h, n + 1).astype(int), np.linspace(0, w, n + 1).astype(int)
            for i in range(n):
                for j in range(n):
                    block = idx[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel()
                    hist = np.bincount(block, minlength=n_bins).astype(np.float32)
                    out.append(weight * hist / (hist.sum() + EPS) / (n * n))
        return np.concatenate(out)
