"""Choosing the score below which a photo is declared "not in the museum"."""

from __future__ import annotations

import numpy as np

from .metrics import precision_recall_f1


def best_threshold(scores, unknown) -> tuple[float, float, float, float]:
    """Threshold that maximises the F1 of the rule ``score < T`` (unknown = positive class).

    Returns ``(T, F1, low, high)``: every T in (low, high] makes the same decisions. Among tied ranges the widest one
    is taken, and T is its middle point.
    """
    scores = np.asarray(scores, float)
    values = np.unique(scores)
    high = np.append(values, values[-1] + 1)
    low = np.append(values[0] - 1, values)
    f1 = np.array([precision_recall_f1(scores < t, unknown)[2] for t in high])
    optimal = np.isclose(f1, f1.max())
    best, start = (-1.0, 0.0, 0.0), None
    for i, ok in enumerate(np.append(optimal, False)):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            lo, hi = low[start], high[i - 1]
            if hi - lo > best[0]:
                best = (hi - lo, lo, hi)
            start = None
    _, lo, hi = best
    return float((lo + hi) / 2), float(f1.max()), float(lo), float(hi)


def leave_one_out(scores, unknown) -> tuple[float, float, float]:
    """Precision, recall and F1 when each photo is decided with the threshold fitted on the others."""
    scores, unknown = np.asarray(scores, float), np.asarray(unknown, bool)
    decisions = []
    for i in range(len(scores)):
        rest = np.arange(len(scores)) != i
        decisions.append(scores[i] < best_threshold(scores[rest], unknown[rest])[0])
    return precision_recall_f1(decisions, unknown)
