"""Draw the README figures from the query sets and ``results/benchmark.json``.

    python -m scripts.make_figures --data data --out assets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon

from museum_retrieval.data import QUERY_SETS, UNKNOWN, image_paths, load_ground_truth, read_image, read_mask, resize_max
from museum_retrieval.matching import fit_homography
from museum_retrieval.metrics import precision_recall_f1
from museum_retrieval.noise import denoise
from museum_retrieval.segmentation import connected_to_border, segment_multi, wall_distance
from museum_retrieval.systems import STAGES, KeypointSystem

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
RIGHT, WRONG = "#0aac23", "#dc3c3d"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "savefig.bbox": "tight", "savefig.pad_inches": 0.12,
})


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def bgr(colour: str):
    return tuple(int(colour[i:i + 2], 16) for i in (5, 3, 1))


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=150, pil_kwargs={"quality": 88} if path.suffix == ".jpg" else None)
    plt.close(fig)
    print(path)


def show(ax, img, title=None, **kwargs):
    ax.imshow(img, **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    if title:
        ax.set_title(title, fontsize=10.5, color=INK)


def matches_figure(system: KeypointSystem, photo: np.ndarray, path: Path, height: int = 620, lines: int = 45) -> None:
    """Museum image - photo - museum image, joined by the verified matches."""
    match = system.match(photo)
    small = system.prepare(photo)
    s = height / small.shape[0]
    centre = cv2.resize(small, None, fx=s, fy=s)
    regions = sorted(match.verified, key=lambda r: r.centre[0])
    panels, gap = [], 60
    for region in regions:
        img = system.prepare(read_image(system.paths[region.search.best]))
        f = 0.62 * height / max(img.shape[:2])
        panels.append((cv2.resize(img, None, fx=f, fy=f), f))
    width = sum(p.shape[1] for p, _ in panels) + centre.shape[1] + 2 * gap
    canvas = np.full((height, width, 3), 255, np.uint8)
    x_photo = panels[0][0].shape[1] + gap
    canvas[:, x_photo:x_photo + centre.shape[1]] = centre
    offsets = [0, width - panels[1][0].shape[1]]
    for (panel, f), x0, region, colour in zip(panels, offsets, regions, (BLUE, ORANGE)):
        y0 = (height - panel.shape[0]) // 2
        canvas[y0:y0 + panel.shape[0], x0:x0 + panel.shape[1]] = panel
        search, ink = region.search, bgr(colour)
        pairs, museum_xy = search.pairs[search.best], system.matcher.museum[search.best].xy
        _, inliers = fit_homography(museum_xy, search.xy, pairs)
        pairs = pairs[inliers]
        outline = (search.best_outline * s + (x_photo, 0)).astype(np.int32)
        cv2.polylines(canvas, [outline.reshape(-1, 1, 2)], True, ink, 4, cv2.LINE_AA)
        for q, m in pairs[:: max(1, len(pairs) // lines)]:
            a = (int(search.xy[q, 0] * s) + x_photo, int(search.xy[q, 1] * s))
            b = (int(museum_xy[m, 0] * f) + x0, int(museum_xy[m, 1] * f) + y0)
            cv2.line(canvas, a, b, ink, 1, cv2.LINE_AA)
            cv2.circle(canvas, a, 3, ink, -1, cv2.LINE_AA)
            cv2.circle(canvas, b, 3, ink, -1, cv2.LINE_AA)
        label = f"#{system.ids[search.best]}: {search.inliers.max()} inliers"
        cv2.putText(canvas, label, (x0 + 4, y0 + panel.shape[0] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2,
                    cv2.LINE_AA)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(path)


def segmentation_figure(photo: np.ndarray, truth: np.ndarray, path: Path) -> None:
    photo = resize_max(denoise(photo), 512)
    distance = wall_distance(photo)
    wall = connected_to_border(distance <= 5.5)
    masks = segment_multi(photo)
    truth = cv2.resize(truth.astype(np.uint8), photo.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    f1 = precision_recall_f1(np.any(masks, 0), truth)[2]

    fig, axes = plt.subplots(1, 4, figsize=(15, 15 / 4 * photo.shape[0] / photo.shape[1] + 0.5))
    show(axes[0], rgb(photo), "Photo")
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
    show(axes[1], np.minimum(distance, 25), "Chroma distance to the wall", cmap=ramp)
    show(axes[2], ~wall, "Not wall", cmap="gray")
    show(axes[3], rgb(photo), f"Paintings (F1 {f1:.3f})")
    for mask, colour in zip(masks, (BLUE, ORANGE)):
        contour = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)
        axes[3].add_patch(Polygon(contour.reshape(-1, 2), fill=False, edgecolor=colour, lw=3))
    fig.subplots_adjust(wspace=0.04)
    save(fig, path)


def retrieval_figure(system: KeypointSystem, folder: Path, indices, path: Path, top: int = 5) -> None:
    """One row per painting: the photo, the answer and the museum images with most inliers."""
    truth, paths = load_ground_truth(folder), image_paths(folder)
    file_of = dict(zip(system.ids, system.paths))
    rows = []
    for i in indices:
        match = system.match(read_image(paths[i]))
        answer = system.decide(match)
        shown = system.decide(match, threshold=0).rankings if answer.unknown else answer.rankings
        for j, ranking in enumerate(shown):
            rows.append((paths[i], answer.unknown, match.score, ranking[:top], truth[i][j] if j < len(truth[i]) else None,
                         j, len(shown)))
    fig, axes = plt.subplots(len(rows), top + 1, figsize=(2.15 * (top + 1), 2.1 * len(rows)))
    for row, (file, unknown, score, ranking, target, j, n) in zip(axes, rows):
        show(row[0], rgb(resize_max(read_image(file), 420)), None if n == 1 else ("Left painting", "Right painting")[j])
        for rank, (ax, i) in enumerate(zip(row[1:], ranking)):
            img = rgb(resize_max(read_image(file_of[i]), 300))
            if unknown:
                img = (img * 0.3 + 255 * 0.7).astype(np.uint8)
            show(ax, img)
            if i == target and not unknown:
                ax.spines[:].set(visible=True, color=RIGHT, linewidth=4)
            if rank == 0:
                verdict = f"Rejected: {score} inliers" if unknown else ("Correct" if i == target else "Wrong")
                right = (target == UNKNOWN) if unknown else (i == target)
                ax.set_title(("✓ " if right else "✗ ") + verdict, fontsize=10.5, color=INK, fontfamily="DejaVu Sans")
    fig.subplots_adjust(hspace=0.22, wspace=0.06)
    save(fig, path)


def benchmark_figure(report: dict, path: Path) -> None:
    """Stage x query set, mAP@1."""
    titles = {"color": "1  Colour", "layout": "2  Layout", "texture": "3  Texture fusion", "keypoints": "4  Keypoints"}
    columns = {"cropped": "Cropped", "wall": "On a wall", "augmented": "Cropped,\nnoise + hue",
               "multi": "Wall, 1–2 paintings,\nnoise + hue", "open_set": "Same, some not\nin the museum"}
    values = np.array([[report[s][q]["mAP@1"] for q in QUERY_SETS] for s in STAGES])
    ramp = LinearSegmentedColormap.from_list("blue", ["#f3f8fe", "#84b9f3", "#257de0", "#0f4a96"])
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.pcolormesh(values, cmap=ramp, vmin=0, vmax=1, edgecolors="white", linewidth=3)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j + 0.5, i + 0.5, f"{v:.3f}", ha="center", va="center", fontsize=12.5, color="white" if v > 0.5 else INK)
    ax.set_yticks(np.arange(len(STAGES)) + 0.5, [titles[s] for s in STAGES], color=INK)
    ax.set_xticks(np.arange(len(columns)) + 0.5, [columns[q] for q in QUERY_SETS], color=INK)
    ax.xaxis.tick_top()
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    save(fig, path)


def rejection_figure(report: dict, path: Path) -> None:
    """Best number of inliers per photo: open-set photos, and the simulated test that fixed the threshold."""
    open_set, simulated = report["keypoints"]["open_set"]["rejection"], report["keypoints"]["simulated_rejection"]
    groups = [
        ("Open-set photos", open_set["known_scores"], open_set["unknown_scores"]),
        ("Simulated", simulated["known_scores"], simulated["unknown_scores"]),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.2))
    rows, y = [], 0
    for name, known, unknown in groups:
        for label, scores, colour in (("in the museum", known, BLUE), ("not in the museum", unknown, ORANGE)):
            spread = np.random.default_rng(0).uniform(-0.22, 0.22, len(scores))
            ax.scatter(np.maximum(scores, 1), y + spread, s=34, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
            rows.append((y, f"{name}: {label} ({len(scores)})"))
            y += 1
    threshold = simulated["threshold"]
    ax.axvline(threshold, color=INK, lw=1.2)
    ax.text(threshold * 1.06, -0.62, f"T = {threshold:g}", va="center", color=INK)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows], color=INK)
    ax.set_ylim(3.5, -0.9)
    ax.set_xlabel("Inliers of the best museum image (log scale)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--results", type=Path, default=Path("results/benchmark.json"))
    ap.add_argument("--out", type=Path, default=Path("assets"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    report = json.loads(args.results.read_text(encoding="utf-8"))
    benchmark_figure(report, args.out / "benchmark.png")
    rejection_figure(report, args.out / "rejection.png")

    open_set, multi = args.data / "open_set", args.data / "multi"
    segmentation_figure(read_image(multi / "00007.jpg"), read_mask(multi / "00007.png"), args.out / "segmentation.jpg")

    system = KeypointSystem(args.data / "museum", cache_dir=args.cache)
    matches_figure(system, read_image(open_set / "00002.jpg"), args.out / "matches.jpg")
    retrieval_figure(system, open_set, [1, 10, 26], args.out / "retrieval.jpg")


if __name__ == "__main__":
    main()
