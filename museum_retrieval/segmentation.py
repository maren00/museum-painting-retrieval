"""Locating the paintings in a photo and removing the wall around them.

Both methods learn the colour of the wall from a strip along the border of the photo:

* ``segment_single``: Gaussian wall model and an automatic (Otsu) threshold; keeps the largest region.
* ``segment_multi``: wall colour conditioned on lightness, up to two paintings, and an edge-based fallback for
  paintings of the same colour as the wall.
"""

from __future__ import annotations

import cv2
import numpy as np

from .data import resize_max


# ---------------------------------------------------------------------------------------------- mask clean-up
def _square(shape, fraction: float) -> np.ndarray:
    """Square structuring element with an odd side, proportional to the short side of the image."""
    side = max(1, int(fraction * min(shape[:2]))) | 1
    return cv2.getStructuringElement(cv2.MORPH_RECT, (side, side))


def _border(shape, dy: int, dx: int) -> np.ndarray:
    strip = np.zeros(shape[:2], bool)
    strip[:dy] = strip[-dy:] = True
    strip[:, :dx] = strip[:, -dx:] = True
    return strip


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Wall-coloured areas enclosed by a painting belong to the painting."""
    padded = np.pad(mask.astype(np.uint8), 1)
    flooded = padded.copy()
    cv2.floodFill(flooded, None, (0, 0), 1)
    return (padded | (1 - flooded)).astype(bool)[1:-1, 1:-1]


def fill_spans(mask: np.ndarray) -> np.ndarray:
    """Fill every row and column between its first and last pixel and keep the intersection.

    A pixel is added only if the painting surrounds it on both axes, so cracks that reach the outside are closed (which
    ``fill_holes`` cannot do) and the region does not grow.
    """
    def between(m):
        return np.logical_or.accumulate(m, 1) & np.logical_or.accumulate(m[:, ::-1], 1)[:, ::-1]

    return between(mask) & between(mask.T).T


def trim_sparse_lines(mask: np.ndarray, min_cover: float = 0.3) -> np.ndarray:
    """Drop the rows and columns of the bounding box that are mostly empty (shadows, cables)."""
    ys, xs = np.where(mask)
    box = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sub = mask[box]
    out = np.zeros_like(mask)
    out[box] = sub & (sub.mean(1) >= min_cover)[:, None] & (sub.mean(0) >= min_cover)[None, :]
    return out if out.sum() > 0.5 * mask.sum() else mask


def fit_quadrilateral(mask: np.ndarray) -> np.ndarray:
    """Replace a region by the quadrilateral that fits its convex hull: a painting is a rectangle in perspective."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    points = np.vstack(contours)
    hull = cv2.convexHull(points)
    perimeter = cv2.arcLength(hull, True)
    for tolerance in np.linspace(0.01, 0.1, 19):
        polygon = cv2.approxPolyDP(hull, tolerance * perimeter, True)
        if len(polygon) <= 4:
            break
    if len(polygon) != 4:
        polygon = cv2.boxPoints(cv2.minAreaRect(points)).astype(np.int32)
    out = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(out, [polygon.reshape(-1, 2)], 1)
    return out.astype(bool)


def _upscale(mask: np.ndarray, shape) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


# ---------------------------------------------------------------------------------------------- one painting
def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(values, bins)
    p, centres = hist / hist.sum(), (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    w1 = 1 - w0
    cumulative = np.cumsum(p * centres)
    mean0 = cumulative / np.maximum(w0, 1e-12)
    mean1 = (cumulative[-1] - cumulative) / np.maximum(w1, 1e-12)
    return float(centres[np.argmax(w0 * w1 * (mean0 - mean1) ** 2)])


def segment_single(img: np.ndarray, border_px: int = 15, work_side: int = 400, keep: float = 0.8) -> list[np.ndarray]:
    """Photo of one painting on a wall -> ``[mask]``."""
    def to_lab(x):
        return cv2.cvtColor(cv2.medianBlur(x, 5), cv2.COLOR_BGR2LAB)

    # Robust Gaussian model of the wall: only the border pixels closest to the median colour are used.
    wall = to_lab(img)[_border(img.shape, border_px, border_px)].astype(np.float64)
    offset = np.linalg.norm(wall - np.median(wall, 0), axis=1)
    wall = wall[offset <= np.quantile(offset, keep)]
    inverse_cov = np.linalg.inv(np.cov(wall.T) + np.eye(3))

    diff = to_lab(resize_max(img, work_side)).astype(np.float64) - wall.mean(0)
    log_distance = np.log1p(np.sqrt(np.einsum("...i,ij,...j->...", diff, inverse_cov, diff)))
    mask = (log_distance > otsu_threshold(log_distance)).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _square(mask.shape, 0.03))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _square(mask.shape, 0.02))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        mask = labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = fill_spans(fill_holes(mask))
    if not mask.any():      # nothing found: keep the whole photo
        mask[:] = True
    return [_upscale(mask, img.shape)]


# ---------------------------------------------------------------------------------------------- up to two paintings
def wall_distance(img: np.ndarray, strip: float = 0.01, iterations: int = 20, dark_gate: float = 30.0) -> np.ndarray:
    """Mahalanobis distance between the chroma of each pixel and that of the wall *at the same lightness*.

    Spotlights and shadows change the lightness L of a wall much more than its chroma (a, b), so the wall is modelled
    as two quadratics a(L) and b(L). They are fitted to the border strip by iteratively re-weighted least squares with
    Huber weights, since labels and frames may reach the border. Pixels much darker than the wall get an infinite
    distance.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float64)
    h, w = lab.shape[:2]
    border = lab[_border(lab.shape, max(2, int(h * strip)), max(2, int(w * strip)))]
    lightness, chroma = border[:, 0] / 255, border[:, 1:]
    design = np.polynomial.polynomial.polyvander(lightness, 2)

    weights = np.ones(len(border))
    coefficients = None
    for _ in range(iterations):
        previous = coefficients
        root = np.sqrt(weights)[:, None]
        coefficients = np.linalg.lstsq(design * root, chroma * root, rcond=None)[0]
        error = np.linalg.norm(chroma - design @ coefficients, axis=1)
        scale = max(0.5, 1.4826 * np.median(np.abs(error - np.median(error))))
        weights = np.minimum(1, 1.5 * scale / np.maximum(error, 1e-6))
        if previous is not None and np.allclose(previous, coefficients, atol=1e-3):
            break

    residual = chroma - design @ coefficients
    centre = np.median(residual, 0)
    residual = residual - centre
    covariance = (residual * weights[:, None]).T @ residual / weights.sum() + np.eye(2)

    # Outside the lightness range seen on the border the polynomial is not extrapolated.
    clamped = np.clip(lab[..., 0] / 255, lightness.min(), lightness.max())
    expected = np.polynomial.polynomial.polyvander(clamped, 2) @ coefficients + centre
    diff = lab[..., 1:] - expected
    distance = np.sqrt(np.einsum("...i,ij,...j->...", diff, np.linalg.inv(covariance), diff))
    distance[lab[..., 0] < np.percentile(border[:, 0], 2) - dark_gate] = np.inf
    return distance


def connected_to_border(mask: np.ndarray, connectivity: int = 8) -> np.ndarray:
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, touching[touching > 0])


def _regions(mask: np.ndarray, min_area: float) -> list[np.ndarray]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [labels == i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area * mask.size]


def _edge_candidates(img, wall_like, found, min_area) -> list[np.ndarray]:
    """Nearly rectangular regions closed by edges that do not touch any painting found by colour."""
    grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    edges = cv2.dilate(cv2.Canny(grey, 50, 150), np.ones((7, 7), np.uint8)) > 0
    enclosed = ~connected_to_border(wall_like & ~edges, connectivity=4)
    enclosed = cv2.morphologyEx(enclosed.astype(np.uint8), cv2.MORPH_OPEN, _square(img.shape, 0.01))
    taken = np.zeros(wall_like.shape, bool)
    if found:
        taken = cv2.dilate(np.any(found, 0).astype(np.uint8), _square(img.shape, 0.03)).astype(bool)
    candidates = [fill_holes(r) for r in _regions(enclosed, min_area) if not (r & taken).any()]
    return [c for c in candidates if c.sum() >= 0.85 * max(fit_quadrilateral(c).sum(), 1)]


def reading_order(centres) -> list[int]:
    """Order of two (x, y) centres: left to right, or top to bottom if they are stacked."""
    (xa, ya), (xb, yb) = centres
    swap = xa > xb if abs(xa - xb) >= abs(ya - yb) else ya > yb
    return [1, 0] if swap else [0, 1]


def segment_multi(
    img: np.ndarray,
    work_side: int = 512,
    max_distance: float = 5.5,
    min_area: float = 0.02,
    second_ratio: float = 0.1,
    max_paintings: int = 2,
) -> list[np.ndarray]:
    """Denoised photo -> one full-size mask per painting (at most two), in reading order."""
    small = resize_max(img, work_side)
    wall_like = wall_distance(small) <= max_distance
    foreground = (~connected_to_border(wall_like)).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, _square(small.shape, 0.01))

    regions = _regions(foreground, min_area)
    if len(regions) < max_paintings:
        regions += _edge_candidates(small, wall_like, regions, min_area)
    if not regions:         # nothing found: keep the whole photo
        return [np.ones(img.shape[:2], bool)]
    regions.sort(key=lambda m: -m.sum())
    regions = [m for m in regions if m.sum() >= second_ratio * regions[0].sum()][:max_paintings]

    masks = [fit_quadrilateral(fill_spans(trim_sparse_lines(fill_holes(m)))) for m in regions]
    if len(masks) == 2:
        centres = [np.argwhere(m).mean(0)[::-1] for m in masks]
        masks = [masks[i] for i in reading_order(centres)]
    return [_upscale(m, img.shape) for m in masks]
