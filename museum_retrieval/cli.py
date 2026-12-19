"""Identify museum paintings in photos."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .data import QUERY_SETS, load_ground_truth, read_image
from .evaluate import available_sets, evaluate_global, evaluate_keypoints, simulated_rejection
from .keypoints import FEATURE_TYPES
from .noise import denoise
from .segmentation import segment_multi
from .systems import STAGES, build


def _photos(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        out += sorted(p.glob("*.jpg")) if p.is_dir() else [p]
    return out


def _build(args, stage):
    if stage != "keypoints":
        return build(stage, args.data / "museum")
    options = dict(method=args.features, cache_dir=args.cache)
    if args.threshold is not None:
        options["threshold"] = args.threshold
    return build(stage, args.data / "museum", **options)


def _write_json(content, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")


def identify(args) -> None:
    system = _build(args, args.stage)
    results = {}
    for path in _photos(args.photos):
        answer = system.identify(read_image(path), on_wall=not args.cropped, k=args.top)
        results[path.name] = answer.rankings
        score = "" if answer.score is None else f"  ({answer.score} inliers)"
        text = "not in the museum" if answer.unknown else " | ".join(str(r) for r in answer.rankings)
        print(f"{path.name}: {text}{score}", flush=True)
    if args.out:
        _write_json(results, args.out)


def segment(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    for path in _photos(args.photos):
        masks = segment_multi(denoise(read_image(path)))
        cv2.imwrite(str(args.out / f"{path.stem}.png"), np.any(masks, 0).astype(np.uint8) * 255)
        print(f"{path.name}: {len(masks)} painting(s)")


def evaluate(args) -> None:
    sets = {k: v for k, v in available_sets(args.data).items() if not args.sets or k in args.sets}
    if not sets:
        sys.exit(f"no annotated query sets in {args.data}")
    report = {}
    for stage in args.stages:
        system = _build(args, stage)
        report[stage] = {}
        truth, matches = [], []         # photos of known paintings, for the simulated rejection test
        for name, folder in sets.items():
            on_wall = QUERY_SETS[name].on_wall
            if stage == "keypoints":
                row, found = evaluate_keypoints(system, folder, on_wall)
                if name in ("augmented", "multi"):
                    truth += load_ground_truth(folder)
                    matches += found
            else:
                row = evaluate_global(system, folder, on_wall)
            report[stage][name] = row
            extra = f"   masks F1 {row['mask']['f1']:.3f}" if "mask" in row else ""
            print(f"{stage:10s} {name:10s} mAP@1 {row['mAP@1']:.3f}   mAP@5 {row['mAP@5']:.3f}{extra}", flush=True)
        if matches:
            result = simulated_rejection(system, truth, matches)
            report[stage]["simulated_rejection"] = result
            print(
                f"{stage:10s} simulated rejection on {result['photos']} photos, T = {result['threshold']:g}: "
                f"known missed {result['known_missed']:.1%}, unknown accepted {result['unknown_accepted']:.1%}",
                flush=True,
            )
    if args.out:
        _write_json(report, args.out)


def main(argv=None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=Path("data"), help="folder with museum/ and the query sets")
    common.add_argument("--cache", type=Path, default=Path("cache"), help="where the museum keypoints are stored")
    common.add_argument("--features", choices=list(FEATURE_TYPES), default="sift", help="keypoints stage only")
    common.add_argument("--threshold", type=float, help="minimum inliers, keypoints stage only (0: never reject)")

    parser = argparse.ArgumentParser(prog="museum_retrieval", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("identify", parents=[common], help="rank the museum paintings for some photos")
    p.add_argument("photos", nargs="+", help="image files or folders")
    p.add_argument("--stage", choices=STAGES, default="keypoints")
    p.add_argument("--cropped", action="store_true", help="the photos show only the painting, without wall")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--out", type=Path, help="also write the rankings to this JSON file")
    p.set_defaults(run=identify)

    p = commands.add_parser("segment", help="write a binary mask of the paintings in each photo")
    p.add_argument("photos", nargs="+", help="image files or folders")
    p.add_argument("--out", type=Path, default=Path("masks"))
    p.set_defaults(run=segment)

    p = commands.add_parser("evaluate", parents=[common], help="run the stages on the annotated query sets")
    p.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    p.add_argument("--sets", nargs="+", choices=list(QUERY_SETS))
    p.add_argument("--out", type=Path, help="write all the metrics to this JSON file")
    p.set_defaults(run=evaluate)

    args = parser.parse_args(argv)
    args.run(args)
