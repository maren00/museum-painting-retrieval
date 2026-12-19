"""Ranking the museum with global descriptors and late fusion of their distances."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

EPS = 1e-10

# distance(query vector, museum matrix) -> one value per painting, lower = more similar
DISTANCES: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "l1": lambda q, db: np.abs(db - q).sum(1),
    "l2": lambda q, db: np.linalg.norm(db - q, axis=1),
    "chi2": lambda q, db: ((db - q) ** 2 / (db + q + EPS)).sum(1),
    "hellinger": lambda q, db: -np.sqrt(db * q).sum(1),
}


class DescriptorIndex:
    """Museum images described by one or more global descriptors.

    Descriptors have different sizes and metrics, so with more than one the distances are standardised over the museum
    (z-score, per query) before adding them. A descriptor that fails on a crop is outvoted by the others.
    """

    def __init__(
        self,
        ids: Sequence[int],
        images: Sequence[np.ndarray],
        descriptors: Mapping[str, tuple[Callable[[np.ndarray], np.ndarray], str]],
    ):
        self.ids = np.asarray(ids)
        self.descriptors = dict(descriptors)
        self.museum = {name: np.stack([f(x) for x in images]) for name, (f, _) in self.descriptors.items()}

    def distances(self, img: np.ndarray) -> np.ndarray:
        """(Fused) distance from a crop to every museum painting."""
        each = [DISTANCES[metric](f(img), self.museum[name]) for name, (f, metric) in self.descriptors.items()]
        if len(each) == 1:
            return each[0]
        return np.sum([(d - d.mean()) / (d.std() + EPS) for d in each], axis=0)

    def rank(self, distances: np.ndarray, k: int) -> list[int]:
        return [int(i) for i in self.ids[np.argsort(distances, kind="stable")[:k]]]
