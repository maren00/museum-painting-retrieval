"""Retrieval and segmentation metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .data import UNKNOWN


def average_precision(relevant: Sequence[int], ranking: Sequence[int], k: int = 10) -> float:
    """AP@k. With a single relevant item this is 1 / rank, or 0 if it is not in the top k."""
    ranking = list(ranking)[:k]
    score, hits = 0.0, 0
    for i, item in enumerate(ranking):
        if item in relevant and item not in ranking[:i]:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k) if relevant else 0.0


def mean_average_precision(truth, predictions, k: int) -> float:
    """mAP@k averaged over paintings, not photos.

    The metric is positional: ranking ``j`` of a photo is compared with painting ``j`` (left to right), so a missed
    painting scores 0 and may also shift the ones after it.
    """
    scores = [
        average_precision([target], rankings[j], k) if j < len(rankings) else 0.0
        for photo, rankings in zip(truth, predictions, strict=True)
        for j, target in enumerate(photo)
    ]
    return float(np.mean(scores))


def known_only(truth, predictions):
    """Drop the photos whose painting is not in the museum."""
    pairs = [(t, p) for t, p in zip(truth, predictions, strict=True) if t != [UNKNOWN]]
    return [t for t, _ in pairs], [p for _, p in pairs]


def precision_recall_f1(predicted, actual) -> tuple[float, float, float]:
    """For binary masks and for binary decisions alike."""
    predicted, actual = np.asarray(predicted, bool), np.asarray(actual, bool)
    tp = np.sum(predicted & actual)
    fp = np.sum(predicted & ~actual)
    fn = np.sum(~predicted & actual)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)
