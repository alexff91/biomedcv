"""Every function is compared with an independent library on random images.

SciPy, scikit-image and OpenCV were written by other people, so a mistake in our code
cannot hide in our own tests.
"""
import cv2
import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial.distance import directed_hausdorff
from skimage import filters, measure as sk
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import biomedcv
from biomedcv import filter as bf, measure, segment

SEEDS = range(12)


def shape(rng):
    return tuple(rng.integers(1, 70, 2))


def picture(rng, size=None):
    size = size or shape(rng)
    smooth = ndimage.gaussian_filter(rng.normal(size=size), rng.uniform(0.5, 4))
    return np.clip(128 + 60 * smooth / (smooth.std() + 1e-9), 0, 255).astype(np.uint8)


def blobs(rng, size=None):
    size = size or shape(rng)
    return ndimage.gaussian_filter(rng.normal(size=size), rng.uniform(0.3, 3)) > rng.uniform(-0.1, 0.1)


def disc(radius):
    r = int(radius)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return np.hypot(y, x) <= radius + 1e-9


@pytest.fixture(params=SEEDS)
def rng(request):
    return np.random.default_rng(request.param)


def test_blur(rng):
    a, sigma = picture(rng).astype(np.float32), float(rng.uniform(0.4, 5))
    assert np.allclose(bf.blur(a, sigma), ndimage.gaussian_filter(a.astype(float), sigma, mode="nearest", truncate=4), atol=2e-3)


def test_median(rng):
    a, radius = picture(rng), int(rng.integers(1, 6))
    assert np.array_equal(bf.median(a, radius), ndimage.median_filter(a, size=2 * radius + 1, mode="nearest"))


def test_despeckle(rng):
    a, radius = picture(rng).astype(float), int(rng.integers(1, 4))
    mean = ndimage.uniform_filter(a, 2 * radius + 1, mode="nearest")
    var = ndimage.uniform_filter(a * a, 2 * radius + 1, mode="nearest") - mean ** 2
    noise = 40.0
    expected = np.where(var > noise, mean + (var - noise) / np.maximum(var, 1e-9) * (a - mean), mean)
    assert np.allclose(bf.despeckle(a, radius, noise), expected, atol=0.02)


def test_stretch(rng):
    a = rng.normal(1000, 300, shape(rng)).astype(np.float32)
    low, high = np.percentile(a.astype(float), (2, 97))
    expected = np.clip((a - low) / max(high - low, 1e-9) * 255, 0, 255)
    assert np.abs(bf.stretch(a, 2, 97).astype(float) - expected).max() < 0.52 or high == low


def test_otsu(rng):
    a = picture(rng, (40, 50))
    ours, theirs = segment.otsu(a).value, filters.threshold_otsu(a)
    assert np.array_equal(a > ours, a > theirs)


def test_distance(rng):
    m, pixel = blobs(rng), tuple(rng.uniform(0.2, 3, 2))
    if m.all():
        assert np.isinf(segment.distance(m, pixel)).all()
    else:
        assert np.allclose(segment.distance(m, pixel), ndimage.distance_transform_edt(m, sampling=pixel))


@pytest.mark.parametrize("radius", [1, 1.5, 2, 4.3])
def test_shapes(rng, radius):
    m = blobs(rng)
    grown = ndimage.binary_dilation(m, disc(radius))
    assert np.array_equal(segment.grow(m, radius), grown)
    shrunk = ndimage.binary_erosion(m, disc(radius), border_value=1)
    assert np.array_equal(segment.shrink(m, radius), shrunk)
    assert np.array_equal(segment.open(m, radius), ndimage.binary_dilation(shrunk, disc(radius)))
    assert np.array_equal(segment.close(m, radius), ndimage.binary_erosion(grown, disc(radius), border_value=1))


def test_fill_holes(rng):
    m = blobs(rng)
    full = ndimage.binary_fill_holes(m)
    assert np.array_equal(segment.fill_holes(m), full)
    holes, count = ndimage.label(full & ~m)
    small = [k for k in range(1, count + 1) if (holes == k).sum() <= 5]
    assert np.array_equal(segment.fill_holes(m, 5), m | np.isin(holes, small))


@pytest.mark.parametrize("corners", [False, True])
def test_label(rng, corners):
    m = blobs(rng)
    ours, count = segment.label(m, corners)
    theirs, expected = ndimage.label(m, np.ones((3, 3)) if corners else None)
    assert count == expected
    # The numbers may differ, but every area of one must be exactly one area of the other.
    assert len(np.unique(np.stack([ours.ravel(), theirs.ravel()]), axis=1).T) == count + (~m).any()


def test_regions(rng):
    a, m = picture(rng, (50, 40)), blobs(rng, (50, 40))
    labels, _ = segment.label(m)
    ours, theirs = segment.regions(labels, a), sk.regionprops(labels.astype(int), a)
    assert len(ours) == len(theirs)
    for o, t in zip(ours, theirs):
        assert (o.label, o.area, o.bounds) == (t.label, t.area, t.bbox)
        assert np.allclose(o.centre, t.centroid) and o.mean == pytest.approx(t.mean_intensity)
        # scikit-image 0.26 treats a pixel as a point. Here it is a square, which adds 1/12.
        points = np.argwhere(labels == o.label)
        axes = 4 * np.sqrt(np.linalg.eigvalsh(np.cov(points.T, bias=True) + np.eye(2) / 12)) if len(points) > 1 else [0.5774 * 2] * 2
        assert (o.width, o.length) == pytest.approx(tuple(axes), abs=1e-4)


def test_border_distance(rng):
    a, b, pixel = blobs(rng, (45, 38)), blobs(rng, (45, 38)), rng.uniform(0.3, 2, 2)
    line = lambda m: np.argwhere(m & ~ndimage.binary_erosion(m)) * pixel
    p, q = line(a), line(b)
    there = np.sqrt(((p[:, None] - q[None]) ** 2).sum(-1))
    both = np.concatenate([there.min(1), there.min(0)])
    ours = measure.border_distance(a, b, tuple(pixel))
    assert ours.largest == pytest.approx(max(directed_hausdorff(p, q)[0], directed_hausdorff(q, p)[0]))
    assert ours.percentile_95 == pytest.approx(np.percentile(both, 95)) and ours.mean == pytest.approx(both.mean())


def test_image_quality(rng):
    a, b = picture(rng, (40, 33)), picture(rng, (40, 33))
    assert measure.ssim(a, b) == pytest.approx(structural_similarity(a, b, data_range=255), abs=1e-6)
    assert measure.psnr(a, b) == pytest.approx(peak_signal_noise_ratio(b, a, data_range=255))


def test_auc_and_counts(rng):
    from sklearn import metrics
    truth, score = blobs(rng, (30, 30)), np.round(rng.normal(size=(30, 30)), 1).astype(np.float32)
    assert measure.auc(score, truth) == pytest.approx(metrics.roc_auc_score(truth.ravel(), score.ravel()))
    found = score > 0
    c = measure.counts(found, truth)
    assert c.sensitivity == pytest.approx(metrics.recall_score(truth.ravel(), found.ravel()))
    assert c.precision == pytest.approx(metrics.precision_score(truth.ravel(), found.ravel()))
    assert c.iou == pytest.approx(metrics.jaccard_score(truth.ravel(), found.ravel()))
    assert measure.dice(found, truth) == pytest.approx(metrics.f1_score(truth.ravel(), found.ravel()))


def test_warp(rng):
    a = picture(rng, (50, 60)).astype(np.float32)
    matrix = np.array([[1, 0, 0], [0, 1, 0]]) + rng.normal(size=(2, 3)) * [0.1, 0.1, 5]
    theirs = ndimage.affine_transform(a.astype(float), matrix[:, :2], matrix[:, 2], (40, 45), order=1, cval=-7)
    ours = biomedcv.warp(a, matrix, (40, 45), outside=-7)
    inside = (ours != -7) & (theirs != -7)
    assert np.allclose(ours[inside], theirs[inside], atol=2e-3) and ((ours == -7) == (theirs == -7)).mean() > 0.99


def test_block_matching(rng):
    first = picture(rng, (60, 60))
    second = np.clip(np.roll(first, (2, -3), (0, 1)) + rng.normal(0, 5, first.shape), 0, 255).astype(np.uint8)
    found = biomedcv.track(first, second)
    for i, j in ((5, 5), (7, 8), (9, 6)):
        r, c = 4 * i, 4 * j
        score = cv2.matchTemplate(second[r - 14:r + 15, c - 14:c + 15], first[r - 8:r + 9, c - 8:c + 9], cv2.TM_CCOEFF_NORMED)
        assert found.confidence[i, j] == pytest.approx(score.max(), abs=1e-4)
        y, x = np.unravel_index(score.argmax(), score.shape)
        assert abs(found.down[i, j] - (y - 6)) <= 0.5 and abs(found.right[i, j] - (x - 6)) <= 0.5
