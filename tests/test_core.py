"""Checks on synthetic images; no dataset needed. Run with ``python -m unittest``."""

import unittest

import cv2
import numpy as np

from museum_retrieval.color import ChannelHistogram, ColorPyramid
from museum_retrieval.descriptors import DescriptorIndex
from museum_retrieval.keypoints import extract
from museum_retrieval.matching import Matcher
from museum_retrieval.metrics import average_precision, mean_average_precision, precision_recall_f1
from museum_retrieval.noise import denoise, impulse_fraction
from museum_retrieval.rejection import best_threshold
from museum_retrieval.segmentation import fill_spans, segment_multi, segment_single
from museum_retrieval.texture import dct, gabor, hog_descriptor, lbp, wavelet


def painting(seed: int, size=(240, 320)) -> np.ndarray:
    """Random coloured shapes: enough structure for every descriptor."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), rng.integers(0, 90, 3), np.uint8)
    for _ in range(60):
        centre = (int(rng.integers(0, size[1])), int(rng.integers(0, size[0])))
        axes = (int(rng.integers(5, 40)), int(rng.integers(5, 40)))
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.ellipse(img, centre, axes, int(rng.integers(0, 180)), 0, 360, colour, -1)
    return img


def on_wall(*paintings) -> tuple[np.ndarray, np.ndarray]:
    """Paintings side by side on a grey wall with a lightness gradient, and their mask."""
    h, w = 400, 60 + sum(p.shape[1] + 60 for p in paintings)
    wall = np.repeat(np.linspace(150, 215, w)[None, :, None], h, 0).repeat(3, 2).astype(np.uint8)
    mask, x = np.zeros((h, w), bool), 60
    for p in paintings:
        wall[80:80 + p.shape[0], x:x + p.shape[1]] = p
        mask[80:80 + p.shape[0], x:x + p.shape[1]] = True
        x += p.shape[1] + 60
    return wall, mask


class Metrics(unittest.TestCase):
    def test_average_precision_is_reciprocal_rank_for_one_target(self):
        self.assertEqual(average_precision([7], [3, 7, 9], 5), 0.5)
        self.assertEqual(average_precision([7], [3, 7, 9], 1), 0.0)

    def test_map_is_positional(self):
        self.assertEqual(mean_average_precision([[1, 2]], [[[1], [2]]], 1), 1.0)
        self.assertEqual(mean_average_precision([[1, 2]], [[[2]]], 1), 0.0)

    def test_threshold_lies_in_the_gap(self):
        t, f1, low, high = best_threshold([3, 5, 7, 53, 80], [True, True, True, False, False])
        self.assertEqual((f1, low, high, t), (1.0, 7, 53, 30))


class Noise(unittest.TestCase):
    def test_only_noisy_images_are_filtered(self):
        clean = cv2.GaussianBlur(painting(0), (5, 5), 1)
        self.assertIs(denoise(clean), clean)
        noisy, rng = clean.copy(), np.random.default_rng(0)
        hit = rng.random(clean.shape[:2]) < 0.03
        noisy[hit] = rng.choice([0, 255], hit.sum())[:, None]
        self.assertLess(impulse_fraction(denoise(noisy)), impulse_fraction(noisy) / 10)


class Segmentation(unittest.TestCase):
    def test_one_painting(self):
        photo, truth = on_wall(painting(1))
        (mask,) = segment_single(photo)
        self.assertGreater(precision_recall_f1(mask, truth)[2], 0.95)

    def test_two_paintings_left_to_right(self):
        photo, truth = on_wall(painting(1), painting(2))
        masks = segment_multi(photo)
        self.assertEqual(len(masks), 2)
        self.assertLess(np.argwhere(masks[0]).mean(0)[1], np.argwhere(masks[1]).mean(0)[1])
        self.assertGreater(precision_recall_f1(np.any(masks, 0), truth)[2], 0.95)

    def test_fill_spans_closes_a_crack_that_reaches_the_outside(self):
        mask = np.zeros((20, 20), bool)
        mask[4:16, 4:16] = True
        mask[8, 6:16] = False
        closed = fill_spans(mask)
        self.assertFalse(closed[8, 6:16].any())     # open to the right: nothing on that side
        mask[9:12, 10] = False
        mask[8, 12:16] = True
        self.assertTrue(fill_spans(mask)[4:16, 4:16].all())


class Retrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.museum = [painting(i) for i in range(6)]

    def test_every_descriptor_finds_a_darker_copy(self):
        query = (self.museum[3] * 0.7).astype(np.uint8)
        descriptors = {
            "histogram": (ChannelHistogram(), "chi2"),
            "pyramid": (ColorPyramid(self.museum), "hellinger"),
            "lbp": (lbp, "chi2"),
            "dct": (dct, "l2"),
            "wavelet": (wavelet, "l1"),
            "gabor": (gabor, "l1"),
            "hog": (hog_descriptor, "l2"),
        }
        for name, descriptor in descriptors.items():
            with self.subTest(name):
                index = DescriptorIndex(range(6), self.museum, {name: descriptor})
                self.assertEqual(index.rank(index.distances(query), 1), [3])
        fused = DescriptorIndex(range(6), self.museum, descriptors)
        self.assertEqual(fused.rank(fused.distances(query), 1), [3])

    def test_keypoints_locate_two_warped_paintings(self):
        photo, _ = on_wall(self.museum[4], self.museum[1])
        h, w = photo.shape[:2]
        tilt = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32([[15, 10], [w - 5, 25], [w - 20, h - 5], [0, h - 20]])
        )
        photo = cv2.warpPerspective(photo, tilt, (w, h))
        for method in ("sift", "rootsift", "orb"):
            with self.subTest(method):
                matcher = Matcher([extract(x, method) for x in self.museum], [x.shape[:2] for x in self.museum], method)
                first = matcher.search(extract(photo, method), (h, w))
                second = matcher.search_second(first, (h, w))
                self.assertEqual({first.best, second.best}, {1, 4})
                self.assertGreater(min(first.inliers.max(), second.inliers.max()), 25)


if __name__ == "__main__":
    unittest.main()
