"""Matching local features and verifying the matches with a homography.

1. Tentative matches: exhaustive nearest neighbours (deterministic) and Lowe's ratio test.
2. Verification: a RANSAC homography from the museum image to the photo, since a painting is flat. Implausible
   homographies are rejected.
3. The score of a museum image is its number of inliers; its number of tentative matches breaks ties.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .keypoints import FEATURE_TYPES, Features

SEED = 42
MIN_MATCHES = 4         # a homography has 8 degrees of freedom: 4 point pairs
RANSAC_PX = 5.0
RANSAC_ITERATIONS = 2000
RANSAC_CONFIDENCE = 0.995
MAX_SCALE = 8.0
MIN_AREA = 0.01         # of the photo


def tentative_matches(query: np.ndarray, museum: np.ndarray, method: str) -> np.ndarray:
    """Descriptors -> M x 2 array of (query index, museum index)."""
    kind = FEATURE_TYPES[method]
    if len(query) < 1 or len(museum) < 2:
        return np.zeros((0, 2), np.int32)
    dist, nearest = cv2.batchDistance(query, museum, kind.distance_dtype, normType=kind.norm, K=2)
    keep = np.flatnonzero(dist[:, 0] < kind.ratio * dist[:, 1])
    pairs = np.column_stack([keep, nearest[keep, 0]]).astype(np.int32)
    if len(pairs):
        # Repeated textures send many query keypoints to the same museum keypoint: only the closest one may vote.
        order = np.argsort(dist[pairs[:, 0], 0], kind="stable")
        _, first = np.unique(pairs[order, 1], return_index=True)
        pairs = pairs[np.sort(order[first])]
    return pairs


def _plausible_outline(homography, museum_shape, photo_shape) -> np.ndarray | None:
    """Outline of the painting in the photo, or None if no camera could have seen it like that."""
    h, w = museum_shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    outline = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    if not cv2.isContourConvex(outline.astype(np.float32)):
        return None
    side = np.roll(outline, -1, 0) - outline
    following = np.roll(side, -1, 0)
    if (side[:, 0] * following[:, 1] - side[:, 1] * following[:, 0]).min() <= 0:     # mirrored or twisted
        return None
    area = cv2.contourArea(outline)
    scale = np.sqrt(area / (w * h))
    if not 1 / MAX_SCALE <= scale <= MAX_SCALE or area < MIN_AREA * photo_shape[0] * photo_shape[1]:
        return None
    return outline


def fit_homography(museum_xy: np.ndarray, photo_xy: np.ndarray, pairs: np.ndarray):
    """RANSAC with a fixed seed -> (homography or None, boolean inlier mask)."""
    cv2.setRNGSeed(SEED)
    homography, mask = cv2.findHomography(
        museum_xy[pairs[:, 1]], photo_xy[pairs[:, 0]], cv2.RANSAC, RANSAC_PX,
        maxIters=RANSAC_ITERATIONS, confidence=RANSAC_CONFIDENCE,
    )
    if homography is None:
        return None, np.zeros(len(pairs), bool)
    return homography, mask.ravel() == 1


def verify(photo_xy, museum_xy, pairs, museum_shape, photo_shape) -> tuple[int, np.ndarray | None]:
    """Tentative matches -> (number of inliers, outline of the painting in the photo)."""
    if len(pairs) < MIN_MATCHES:
        return 0, None
    homography, inliers = fit_homography(museum_xy, photo_xy, pairs)
    if homography is None:
        return 0, None
    outline = _plausible_outline(homography, museum_shape, photo_shape)
    return (int(inliers.sum()), outline) if outline is not None else (0, None)


@dataclass
class Search:
    """Result of matching one image (or one region of it) against the whole museum."""

    inliers: np.ndarray                     # per museum image
    matches: np.ndarray                     # per museum image
    outlines: list[np.ndarray | None]       # per museum image, in pixels of the searched image
    pairs: list[np.ndarray]
    xy: np.ndarray

    @property
    def best(self) -> int:
        return int(np.argmax(self.inliers))

    @property
    def best_outline(self) -> np.ndarray | None:
        return self.outlines[self.best]

    def order(self) -> np.ndarray:
        return np.lexsort((-self.matches, -self.inliers))


class Matcher:
    def __init__(self, museum: Sequence[Features], shapes: Sequence[tuple[int, int]], method: str):
        self.museum, self.shapes, self.method = museum, shapes, method
        self._pool = ThreadPoolExecutor(os.cpu_count())

    def _verify_all(self, xy, all_pairs, photo_shape) -> Search:
        def one(args):
            features, pairs, shape = args
            return verify(xy, features.xy, pairs, shape, photo_shape)

        results = list(self._pool.map(one, zip(self.museum, all_pairs, self.shapes)))
        return Search(
            inliers=np.array([n for n, _ in results]),
            matches=np.array([len(p) for p in all_pairs]),
            outlines=[outline for _, outline in results],
            pairs=all_pairs,
            xy=xy,
        )

    def search(self, features: Features, photo_shape) -> Search:
        pairs = list(self._pool.map(lambda m: tentative_matches(features.desc, m.desc, self.method), self.museum))
        return self._verify_all(features.xy, pairs, photo_shape)

    def search_second(self, first: Search, photo_shape, grow: float = 1.05) -> Search | None:
        """Sequential RANSAC: drop the keypoints inside the painting already found and verify again."""
        outline = first.best_outline
        if outline is None:
            return None
        centre = outline.mean(0)
        inside = np.zeros(photo_shape, np.uint8)
        cv2.fillConvexPoly(inside, ((outline - centre) * grow + centre).astype(np.int32), 1)
        x = np.clip(first.xy[:, 0].astype(int), 0, photo_shape[1] - 1)
        y = np.clip(first.xy[:, 1].astype(int), 0, photo_shape[0] - 1)
        outside = inside[y, x] == 0
        second = self._verify_all(first.xy, [p[outside[p[:, 0]]] for p in first.pairs], photo_shape)
        second.inliers[first.best] = 0
        return second
