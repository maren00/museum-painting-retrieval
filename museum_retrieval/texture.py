"""Texture descriptors: LBP, block DCT, Haar wavelets, Gabor energies and HOG.

All of them work on the grey image resized to a fixed square, so a change of hue does not affect them and block k of a
query covers the same part of the painting as block k of the museum image.
"""

from __future__ import annotations

import cv2
import numpy as np
import pywt
from skimage.feature import hog, local_binary_pattern

EPS = 1e-10


def grey_square(img: np.ndarray, size: int = 256) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size, size), interpolation=cv2.INTER_AREA)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + EPS)


def _blocks(x: np.ndarray, grid: int):
    """Yield the blocks of a grid x grid partition, row by row."""
    h, w = x.shape
    ys, xs = np.linspace(0, h, grid + 1, dtype=int), np.linspace(0, w, grid + 1, dtype=int)
    for i in range(grid):
        for j in range(grid):
            yield x[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]


def lbp(img: np.ndarray, size: int = 256, points: int = 8, radius: float = 2, grid: int = 10) -> np.ndarray:
    """Histogram of the 256 local binary patterns of every block."""
    codes = local_binary_pattern(grey_square(img, size), points, radius, method="default").astype(np.uint8)
    hists = [np.bincount(b.ravel(), minlength=2 ** points).astype(np.float32) for b in _blocks(codes, grid)]
    return np.concatenate([h / (h.sum() + EPS) for h in hists]).astype(np.float32)


def _zigzag(n: int) -> list[tuple[int, int]]:
    order = []
    for diagonal in range(2 * n - 1):
        cells = [(i, diagonal - i) for i in range(n) if 0 <= diagonal - i < n]
        order.extend(cells if diagonal % 2 == 0 else cells[::-1])
    return order


def dct(img: np.ndarray, size: int = 256, grid: int = 4, keep: int = 36) -> np.ndarray:
    """First zig-zag DCT coefficients of every block, without the DC term (brightness) and block-normalised."""
    grey = grey_square(img, size).astype(np.float32) / 255
    rows, cols = np.array(_zigzag(size // grid)[1:keep + 1]).T
    return np.concatenate([_unit(cv2.dct(b.copy())[rows, cols]) for b in _blocks(grey, grid)])


def wavelet(img: np.ndarray, size: int = 256, levels: int = 3, grid: int = 8) -> np.ndarray:
    """Mean magnitude and standard deviation of every Haar sub-band, per block."""
    approx, *details = pywt.wavedec2(grey_square(img, size).astype(np.float32) / 255, "haar", level=levels)
    bands = [(approx - approx.mean()) / (approx.std() + 1e-6)]
    bands += [band for level in details for band in level]
    return _unit([s for band in bands for b in _blocks(band, grid) for s in (np.mean(np.abs(b)), np.std(b))])


def gabor(
    img: np.ndarray,
    size: int = 256,
    wavelengths: tuple[float, ...] = (4.0, 8.0, 16.0),
    orientations: int = 6,
    grid: int = 12,
) -> np.ndarray:
    """Mean and standard deviation of the energy of a Gabor filter bank, per block."""
    grey = grey_square(img, size).astype(np.float32) / 255
    angles = np.arange(orientations, dtype=np.float32) * np.pi / orientations
    out = []
    for wavelength in wavelengths:
        sigma = 0.56 * wavelength
        ksize = int(max(7, round(6 * sigma))) | 1
        for theta in angles:
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, float(theta), wavelength, 0.5, 0, ktype=cv2.CV_32F)
            energy = np.abs(cv2.filter2D(grey, cv2.CV_32F, kernel - kernel.mean()))
            out.extend(s for b in _blocks(energy, grid) for s in (b.mean(), b.std()))
    return _unit(out)


def hog_descriptor(img: np.ndarray) -> np.ndarray:
    """Histogram of oriented gradients: 16-px cells on a 128-px square, 8 orientations, 2x2 block normalisation."""
    return _unit(hog(grey_square(img, 128), orientations=8, pixels_per_cell=(16, 16), cells_per_block=(2, 2)))
