"""The four stages of the system behind one interface.

    system = build("keypoints", "data/museum")
    answer = system.identify(photo, on_wall=True)
    answer.rankings     # [[best id, second best, ...], ...], one ranking per painting in reading order

=============  =======================  ==================================  =====================================
stage          preprocessing            locating the paintings              ranking
=============  =======================  ==================================  =====================================
``color``      --                       --                                  1D HSV histograms, chi-square
``layout``     --                       Gaussian wall model, one painting   pyramid of 3D YCrCb histograms
``texture``    median, if noisy         lightness-aware wall model, up to   HOG + wavelet + colour pyramid,
                                        two paintings                       z-score fusion
``keypoints``  median, if noisy         sequential RANSAC + the regions of  SIFT, ratio test, homography inliers;
                                        the previous stage                  rejects unknown paintings
=============  =======================  ==================================  =====================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .color import ChannelHistogram, ColorPyramid
from .data import UNKNOWN, crop_to_mask, image_id, image_paths, read_image, resize_max
from .descriptors import DescriptorIndex
from .keypoints import extract, museum_features
from .matching import MIN_MATCHES, Matcher, Search
from .noise import denoise
from .segmentation import reading_order, segment_multi, segment_single
from .texture import hog_descriptor, wavelet

TOP_K = 10
STAGES = ("color", "layout", "texture", "keypoints")


@dataclass
class Answer:
    rankings: list[list[int]]               # one per painting; [[-1]] when the photo is rejected as unknown
    mask: np.ndarray | None = None          # union of the located paintings, if the stage segments the photo
    score: float | None = None              # inliers of the best museum image (keypoint stage)

    @property
    def unknown(self) -> bool:
        return self.rankings == [[UNKNOWN]]


class GlobalDescriptorSystem:
    """Stages 1-3: locate, crop, describe each painting with global descriptors, rank."""

    def __init__(self, museum_dir, stage: str):
        self.stage = stage
        paths = image_paths(museum_dir, "bbdd_*.jpg")
        images = [resize_max(self._clean(read_image(p))) for p in paths]
        if stage == "color":
            descriptors = {"histogram": (ChannelHistogram(), "chi2")}
        elif stage == "layout":
            descriptors = {"pyramid": (ColorPyramid(images), "hellinger")}
        else:
            descriptors = {
                "hog": (hog_descriptor, "l2"),
                "wavelet": (wavelet, "l1"),
                "color": (ColorPyramid(images), "hellinger"),
            }
        self.index = DescriptorIndex([image_id(p) for p in paths], images, descriptors)

    def _clean(self, img):
        return denoise(img) if self.stage == "texture" else img

    def identify(self, photo: np.ndarray, on_wall: bool = True, k: int = TOP_K) -> Answer:
        photo = self._clean(photo)
        if not on_wall or self.stage == "color":
            crops, mask = [resize_max(photo)], None
        else:
            masks = segment_single(photo) if self.stage == "layout" else segment_multi(photo)
            mask = np.any(masks, 0)
            crops = [crop_to_mask(photo, m) for m in masks]
        return Answer([self.index.rank(self.index.distances(c), k) for c in crops], mask)


@dataclass
class Region:
    """A painting candidate and its centre in the photo (None if no plausible outline was found)."""

    search: Search
    centre: np.ndarray | None


@dataclass
class PhotoMatch:
    """Everything the decision needs, so that thresholds can be changed without matching again."""

    verified: list[Region] = field(default_factory=list)    # whole photo, then what is left of it
    layout: Region | None = None                            # the segmented region that the first match does not cover

    @property
    def score(self) -> int:
        return int(max(r.search.inliers.max() for r in self.verified))


class KeypointSystem:
    """Stage 4: geometric verification of local features, up to two paintings, rejection of unknown ones."""

    def __init__(
        self,
        museum_dir,
        method: str = "sift",
        threshold: float = 25,          # minimum inliers; see "Rejecting unknown paintings" in the README
        second_min: float = 10,         # a second painting needs at least this many, whatever the threshold
        work_side: int = 800,
        cache_dir="cache",
    ):
        self.method, self.threshold, self.second_min, self.work_side = method, threshold, second_min, work_side
        self.paths = image_paths(museum_dir, "bbdd_*.jpg")
        self.ids = [image_id(p) for p in self.paths]
        images = [self.prepare(read_image(p)) for p in self.paths]
        features = museum_features(self.ids, images.__getitem__, method, Path(cache_dir), f"w{work_side}")
        self.matcher = Matcher(features, [x.shape[:2] for x in images], method)

    def prepare(self, img: np.ndarray) -> np.ndarray:
        return resize_max(denoise(img), self.work_side)

    def match(self, photo: np.ndarray, on_wall: bool = True) -> PhotoMatch:
        photo = denoise(photo)
        small = resize_max(photo, self.work_side)
        shape, scale = small.shape[:2], max(photo.shape[:2]) / max(small.shape[:2])

        def region(search: Search) -> Region:
            outline = search.best_outline
            return Region(search, None if outline is None else outline.mean(0) * scale)

        first = region(self.matcher.search(extract(small, self.method), shape))
        result = PhotoMatch([first])
        if first.search.inliers.max() < MIN_MATCHES or first.centre is None:
            return result
        result.verified.append(region(self.matcher.search_second(first.search, shape)))
        if on_wall:
            result.layout = self._uncovered_region(photo, first.centre)
        return result

    def _uncovered_region(self, photo, centre) -> Region | None:
        """If the segmentation sees two paintings and the first match explains one, search the other on its own."""
        boxes = [cv2.boundingRect(m.astype(np.uint8)) for m in segment_multi(photo)]
        others = [
            (x, y, w, h) for x, y, w, h in boxes if not (x <= centre[0] <= x + w and y <= centre[1] <= y + h)
        ]
        if len(boxes) != 2 or len(others) != 1:
            return None
        x, y, w, h = others[0]
        crop = resize_max(photo[y:y + h, x:x + w], self.work_side)
        search = self.matcher.search(extract(crop, self.method), crop.shape[:2])
        return Region(search, np.array([x + w / 2, y + h / 2]))

    def decide(self, match: PhotoMatch, threshold: float | None = None, k: int = TOP_K) -> Answer:
        """Matches -> answer. A threshold of 0 never rejects."""
        threshold = self.threshold if threshold is None else threshold
        first = match.verified[0]
        if first.search.inliers.max() < threshold:
            return Answer([[UNKNOWN]], score=match.score)
        regions = [first]
        if len(match.verified) == 2:
            second = match.verified[1]
            if second.centre is not None and second.search.inliers.max() >= max(threshold, self.second_min):
                regions.append(second)
            elif match.layout is not None:      # not verified, but something hangs there: keep its place and ranking
                regions.append(match.layout)
        if len(regions) == 2:
            regions = [regions[i] for i in reading_order([r.centre for r in regions])]
        return Answer([[self.ids[i] for i in r.search.order()[:k]] for r in regions], score=match.score)

    def identify(self, photo: np.ndarray, on_wall: bool = True, k: int = TOP_K) -> Answer:
        return self.decide(self.match(photo, on_wall), k=k)


def build(stage: str, museum_dir, **kwargs):
    """Index the museum with one of the stages: color, layout, texture or keypoints."""
    if stage == "keypoints":
        return KeypointSystem(museum_dir, **kwargs)
    if stage not in STAGES:
        raise ValueError(f"unknown stage '{stage}', expected one of {STAGES}")
    return GlobalDescriptorSystem(museum_dir, stage, **kwargs)
