"""Benchmark: every stage on every annotated query set."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import QUERY_SETS, UNKNOWN, image_paths, load_ground_truth, read_image, read_mask
from .metrics import known_only, mean_average_precision, precision_recall_f1
from .rejection import best_threshold, leave_one_out
from .systems import KeypointSystem


def _retrieval(truth, predictions) -> dict:
    return {f"mAP@{k}": mean_average_precision(truth, predictions, k) for k in (1, 5)}


def _right_count(truth, predictions) -> int:
    return sum(len(p) == len(t) for p, t in zip(predictions, truth))


def evaluate_global(system, folder: Path, on_wall: bool) -> dict:
    """mAP, and the mean mask precision / recall / F1 over the photos if the stage segments them."""
    truth = load_ground_truth(folder)
    predictions, masks = [], []
    for path in image_paths(folder):
        answer = system.identify(read_image(path), on_wall)
        predictions.append(answer.rankings)
        if answer.mask is not None and path.with_suffix(".png").exists():
            masks.append(precision_recall_f1(answer.mask, read_mask(path.with_suffix(".png"))))
    row = _retrieval(truth, predictions)
    if masks:
        row["mask"] = dict(zip(("precision", "recall", "f1"), np.mean(masks, 0).tolist()))
    if on_wall:
        row["photos_with_right_count"] = _right_count(truth, predictions)
    if [UNKNOWN] in truth:
        row["known_only"] = _retrieval(*known_only(truth, predictions))
    return row


def evaluate_keypoints(system: KeypointSystem, folder: Path, on_wall: bool) -> tuple[dict, list]:
    """Returns the metrics and the matches, so that the rejection test does not have to match again."""
    truth = load_ground_truth(folder)
    matches = [system.match(read_image(p), on_wall) for p in image_paths(folder)]
    predictions = [system.decide(m).rankings for m in matches]
    row = _retrieval(truth, predictions)
    if on_wall:
        row["photos_with_right_count"] = _right_count(truth, predictions)
    if [UNKNOWN] in truth:
        unknown = [t == [UNKNOWN] for t in truth]
        rejected = [p == [[UNKNOWN]] for p in predictions]
        scores = [m.score for m in matches]
        _, f1, low, high = best_threshold(scores, unknown)
        row["known_only"] = _retrieval(*known_only(truth, predictions))
        row["without_rejection"] = _retrieval(truth, [system.decide(m, threshold=0).rankings for m in matches])
        row["rejection"] = {
            **dict(zip(("precision", "recall", "f1"), precision_recall_f1(rejected, unknown))),
            "leave_one_out_f1": leave_one_out(scores, unknown)[2],
            "best_f1": f1,
            "optimal_range": [low, high],
            "known_scores": [s for s, u in zip(scores, unknown) if not u],
            "unknown_scores": [s for s, u in zip(scores, unknown) if u],
        }
    return row, matches


def simulated_rejection(system: KeypointSystem, truth, matches) -> dict:
    """Use photos of known paintings twice: as they are, and with their own paintings removed from the museum."""
    position = {i: n for n, i in enumerate(system.ids)}
    known = np.array([m.score for m in matches])
    unknown = np.array([
        max(np.delete(r.search.inliers, [position[i] for i in photo]).max() for r in m.verified)
        for photo, m in zip(truth, matches, strict=True)
    ])
    t = system.threshold
    return {
        "photos": len(truth),
        "threshold": t,
        "known_missed": float(np.mean(known < t)),
        "unknown_accepted": float(np.mean(unknown >= t)),
        "known_scores": known.tolist(),
        "unknown_scores": unknown.tolist(),
    }


def available_sets(data_dir) -> dict[str, Path]:
    folders = {name: Path(data_dir) / name for name in QUERY_SETS}
    return {name: folder for name, folder in folders.items() if (folder / "gt_corresps.pkl").exists()}
