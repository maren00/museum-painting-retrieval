# Museum painting retrieval

Identify the paintings in a photo taken in a museum by searching a collection of 287 reference images, with classical computer vision and no training.

![Two paintings found in one photo, with the verified matches to their museum images](assets/matches.jpg)

*One query photo (centre) with two paintings and a shifted hue. Each line is a SIFT match that agrees with the homography between the photo and the museum image.*

## Overview

The input is a photo. The output is, for each painting in it, a ranking of the museum collection, or "not in the museum". The photos differ from the reference images in several ways:

- the light changes between shots, and some photos have shifted hues or impulse noise;
- the wall, labels and shadows are visible, and there may be one or two paintings;
- some paintings are not in the collection at all, so always returning the nearest image is wrong.

The system was built in four stages. Each one was a response to what the previous one could not do, and the earlier stages stay available behind the same interface. Built in a team of four.

## Approach

```mermaid
flowchart LR
    P[Photo] --> N{Impulse<br>noise?}
    N -- yes --> M[Median 3x3, twice]
    N -- no --> G
    M --> G[SIFT keypoints]
    G --> R[Ratio test +<br>RANSAC homography<br>per museum image]
    R --> S[Remove matched area,<br>verify again]
    M --> W[Wall model:<br>up to 2 regions]
    N -- no --> W
    W --> L[Search the region that<br>was not explained]
    S --> D{Inliers >= 25?}
    L --> D
    D -- yes --> A[Ranking per painting,<br>left to right]
    D -- no --> U[Not in the museum]
```

| Stage | Locating the paintings | Describing and ranking | What it added |
|---|---|---|---|
| 1 Colour | none | 1D HSV histograms, χ² | Illumination normalisation |
| 2 Layout | Gaussian wall model + Otsu, one painting | Pyramid of 3D YCrCb histograms, Hellinger | *Where* the colours are |
| 3 Texture fusion | Wall chroma conditioned on lightness, up to two paintings | HOG + Haar wavelets + stage 2, z-score fusion | Robustness to noise and hue changes |
| 4 Keypoints | Sequential RANSAC, with stage 3 regions as a fallback | SIFT, ratio test, homography inliers | Geometric verification and rejection |

### 1. Colour

Each channel is scaled to mean 128 before computing the histograms, which cancels a change of light that multiplies each channel by a constant. This step alone takes mAP@1 from 0.50 to 0.90 on the cropped photos. The errors that remain are paintings with the same palette: a global histogram knows which colours there are, not where.

### 2. Layout

The image is divided into 1x1, 2x2, 4x4 and 8x8 grids with one 3D histogram per block, and finer levels weigh more. Two details matter:

- **Bins follow the data.** Cr and Cb occupy a narrow part of [0, 255], so uniform bins leave nearly all pixels in two or three of them. The bins span the 0.5-99.5 percentile range measured on the museum images.
- **An inner margin of 5 % is ignored**, because a strip of wall left by an imperfect crop changes both the normalisation and the grid.

### 3. Noise, segmentation and texture

**Noise.** A pixel is an impulse if it is more than 40 grey levels above or below all of its 8 neighbours. In the development data every noisy photo has at least 0.98 % of such pixels and no clean image exceeds 0.25 % (16 noisy photos, 391 clean images), so a 0.5 % threshold separates them. Only noisy photos are filtered, because the median also erases the texture of clean ones.

**Segmentation.** Spotlights and shadows change the lightness of a wall far more than its chroma. The wall is therefore modelled as chroma (a, b) as a quadratic function of lightness, fitted robustly to a 1 % strip along the border. Wall is whatever is close to that curve *and* connected to the border. The remaining regions are cleaned and replaced by the quadrilateral that fits them. If fewer than two are found, rectangular regions closed by edges are added, which recovers white paper on a white wall.

![Segmentation steps: photo, distance to the wall model, regions, final outlines](assets/segmentation.jpg)

**Fusion.** With automatic crops, each descriptor fails on different paintings. Their distances are standardised over the museum and added:

| Descriptor, photos with 1-2 paintings | mAP@1 | mAP@5 |
|---|---|---|
| Colour pyramid (stage 2) | 0.897 | 0.923 |
| HOG | 0.897 | 0.906 |
| Haar wavelets | 0.974 | 0.987 |
| HOG + wavelets + colour | **1.000** | **1.000** |

LBP, block DCT and a Gabor filter bank were also tested and are included in [`texture.py`](museum_retrieval/texture.py).

### 4. Keypoints and geometry

A painting is flat, so the correct matches between a photo and its museum image must agree on one homography. For each of the 287 images the system matches SIFT descriptors exhaustively, applies Lowe's ratio test, lets each museum keypoint vote once, fits a homography with RANSAC, and discards outlines no camera could produce (mirrored, twisted or of implausible size). The score is the number of inliers. Between the right painting and the best wrong one the median margin is 10x when counting matches and 44x when counting inliers.

The SIFT contrast threshold is halved to 0.02. With the default, 58 of the 287 museum images have fewer than 500 keypoints; with 0.02 only 12 do.

**Two paintings.** The area of the first painting is removed and the remaining matches are verified again. This misses plain canvases with almost no keypoints, while the segmentation misses white mats on white walls. The final rule uses matching to find the paintings and the segmentation to keep the position of one that could not be verified:

| Strategy on the open-set photos | mAP@1 | Photos with the right number of paintings |
|---|---|---|
| Segmented regions only | 0.897 | 29 / 30 |
| Whole photo only | 0.923 | 29 / 30 |
| Combined | **0.974** | 30 / 30 |

## Results

mAP@1 of every stage on the same five annotated query sets, counted per painting:

![mAP@1 of the four stages on five query sets](assets/benchmark.png)

| Query set | Photos | Paintings | Contents |
|---|---|---|---|
| Cropped | 30 | 30 | Only light changes |
| On a wall | 30 | 30 | One painting per photo |
| Cropped, noise + hue | 30 | 30 | 7 noisy photos, 14 with shifted hue |
| Wall, 1-2 paintings | 30 | 39 | 9 photos with two paintings, noise and hue changes |
| Open set | 30 | 39 | 29 known paintings and 10 photos of unknown ones |

Compare down a column, not across: the sets differ in difficulty. Stages 1-3 always answer, so on the open set they lose the 10 unknown photos by construction. Counting only the 29 known paintings there, stage 3 scores 0.931 and stage 4 scores 0.966.

**The last stage is not better everywhere.** Texture fusion is perfect on the four sets where every painting is known, and the keypoint stage misses one or two paintings in each. What it adds is a score with an absolute meaning, which is what makes rejection possible.

Mean mask quality over the photos, at pixel level:

| Segmentation | Set | Precision | Recall | F1 |
|---|---|---|---|---|
| Stage 2, one painting | On a wall | 0.953 | 0.963 | 0.954 |
| Stage 3, up to two | On a wall | 0.977 | 0.977 | 0.977 |
| Stage 2, one painting | Wall, 1-2 paintings | 0.963 | 0.806 | 0.857 |
| Stage 3, up to two | Wall, 1-2 paintings | 0.986 | 0.966 | 0.973 |

![Retrieval examples: correct answers for one and two paintings, and a rejected photo](assets/retrieval.jpg)

*Green: the right museum image. Last row: a painting that is not in the collection. The faded images are its best candidates, all with too few inliers.*

### Rejecting unknown paintings

A photo is rejected when its best museum image has fewer than 25 inliers. On the open set this rejects the 10 unknown photos and one known one (precision 0.909, recall 1.000, F1 0.952). Without rejection, mAP@1 drops from 0.974 to 0.718.

Any threshold above 7 and up to 53 gives that same F1, so the open set cannot choose one. The value comes from 60 other photos, each used twice: as it is, and with its own painting removed from the museum to simulate an unknown one. At 25 inliers, 3.3 % of the known photos are missed and no simulated unknown is accepted. The highest score of a simulated unknown is 23, because the collection contains near-duplicates.

![Inliers of the best museum image for known and unknown paintings](assets/rejection.png)

The same test chose the descriptor, since the three options tie on the open set. RootSIFT and ORB use the threshold in the middle of their own best range there:

| Features | Minimum inliers | Open set, mAP@1 | Simulated: known missed | Simulated: unknown accepted |
|---|---|---|---|---|
| **SIFT** | 25 | 0.974 | 3.3 % | 0.0 % |
| RootSIFT | 30 | 0.974 | 6.7 % | 1.7 % |
| ORB | 8 | 0.974 | 1.7 % | 8.3 % |

SIFT at 30 misses 6.7 % and accepts 0.0 %, so its advantage over RootSIFT is a single photo.

### Limitations

- The sets are small. One painting is worth about 0.03 of mAP, so differences of one or two paintings are not conclusive.
- Design choices were made on these same sets. On photos whose answers were not available during development, mAP@1 was 0.73-0.77 for two variants of stage 1 (0.90 here), 0.90 for stage 2 on wall photos (1.000 here), and 1.00 on cropped and 0.90 on wall photos for stage 3 (1.000 here). No such score is available for stage 4.
- Paintings with almost no local structure fail. The one miss in the open set is a black plastic sheet whose reflections change from photo to photo: 5 inliers.
- In a photo with one known and one unknown painting, the unknown one may still get a ranking. No photo in the sets tests this.
- Matching is exhaustive, and its cost grows linearly with the collection. In the original runs a photo took about 2 s with keypoints and 0.1 s with a fusion of four texture descriptors.

## Repository structure

```
museum_retrieval/
  systems.py        the four stages behind one interface
  color.py          1D histograms, pyramid of 3D histograms
  texture.py        LBP, DCT, wavelets, Gabor, HOG
  noise.py          impulse detector and filter
  segmentation.py   wall models and mask clean-up
  descriptors.py    distances and late fusion
  keypoints.py      SIFT, RootSIFT, ORB and the feature cache
  matching.py       ratio test, RANSAC, sequential search
  rejection.py      threshold selection
  metrics.py, evaluate.py, data.py, cli.py
scripts/make_figures.py
tests/              synthetic images, no dataset needed
notebooks/          one photo, step by step
results/            metrics behind the benchmark and the feature comparison
```

## Getting started

```bash
pip install -r requirements.txt
python -m unittest discover tests
```

The photos are not distributed here. Any collection works with this layout:

```
data/
  museum/      bbdd_00000.jpg, bbdd_00001.jpg, ...      reference images
  open_set/    00000.jpg, ..., gt_corresps.pkl          one folder per query set (optional)
```

`gt_corresps.pkl` is a pickled list with the museum ids of each photo, left to right (`[[48, 251], [-1], ...]`, where `-1` is an unknown painting). Optional binary masks `00000.png` enable the segmentation metrics.

```bash
# Who is in this photo?
python -m museum_retrieval identify photo.jpg

# An earlier stage, on photos that are already cropped
python -m museum_retrieval identify photos/ --stage layout --cropped

# Masks of the paintings
python -m museum_retrieval segment photos/ --out masks

# The benchmark
python -m museum_retrieval evaluate --out results/benchmark.json
```

```python
from museum_retrieval.data import read_image
from museum_retrieval.systems import build

system = build("keypoints", "data/museum")
answer = system.identify(read_image("photo.jpg"))
answer.rankings      # [[48, ...], [251, ...]] or [[-1]]
```

The first run extracts the museum keypoints and caches them (about 250 MB).

## Tech stack

Python, OpenCV, NumPy, scikit-image, PyWavelets, Matplotlib.

## References

- D. G. Lowe. Distinctive image features from scale-invariant keypoints. IJCV, 2004.
- R. Arandjelović, A. Zisserman. Three things everyone should know to improve object retrieval. CVPR, 2012.
- E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: an efficient alternative to SIFT or SURF. ICCV, 2011.
- M. A. Fischler, R. C. Bolles. Random sample consensus. Communications of the ACM, 1981.
- S. Lazebnik, C. Schmid, J. Ponce. Beyond bags of features: spatial pyramid matching. CVPR, 2006.
- N. Dalal, B. Triggs. Histograms of oriented gradients for human detection. CVPR, 2005.
- T. Ojala, M. Pietikäinen, T. Mäenpää. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. TPAMI, 2002.

The idea of conditioning the wall chroma on lightness comes from another group that worked on the same photos; the implementation here is our own.
