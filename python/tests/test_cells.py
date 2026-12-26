import numpy as np
import pytest
from scipy import ndimage

import biomedcv
from biomedcv import segment
from biomedcv.synth import make_cells


def test_touching_cells_are_counted():
    # Single images differ, so the limits are for the mean of ten images with 60 cells each.
    errors, joined, found = [], [], []
    for seed in range(10):
        image, truth = make_cells(seed)
        labels, count, confidence = biomedcv.find_cells(image)
        assert confidence > 0.7
        errors.append(abs(count - truth.max()))
        joined.append(truth.max() - segment.label(labels > 0)[1])
        # A true cell is found if one found cell covers more than half of the joint area.
        for t in range(1, truth.max() + 1):
            inside = truth == t
            best = np.bincount(labels[inside]).argmax()
            found.append(best > 0 and biomedcv.counts(labels == best, inside).iou > 0.5)
    assert np.mean(errors) < 2 and max(errors) < 8
    assert np.mean(joined) > 15  # without separation many cells are lost
    assert np.mean(found) > 0.93


@pytest.mark.parametrize("seed", range(6))
def test_split_keeps_the_mask_and_every_part_is_connected(seed):
    mask = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(120, 90)), 3) > 0.02
    labels, count = segment.split_touching(mask)
    assert np.array_equal(labels > 0, mask)
    assert np.array_equal(np.unique(labels[mask]), np.arange(1, count + 1))
    assert count >= segment.label(mask)[1]
    for k in range(1, count + 1):
        assert segment.label(labels == k)[1] == 1


@pytest.mark.parametrize("size", [(60, 7), (7, 60), (40, 12)])
def test_long_objects_stay_whole(size):
    mask = np.zeros((80, 80), bool)
    mask[5:5 + size[0], 5:5 + size[1]] = True
    assert segment.split_touching(mask)[1] == 1


def test_regions_measure_known_cells():
    r, c = np.mgrid[0:100, 0:100]
    mask = ((r - 40) / 20) ** 2 + ((c - 55) / 10) ** 2 <= 1
    (cell,) = segment.regions(segment.label(mask)[0], np.where(mask, 80, 10))
    assert cell.centre == pytest.approx((40, 55)) and cell.mean == 80
    assert cell.length == pytest.approx(40, rel=0.02) and cell.width == pytest.approx(20, rel=0.02)
    assert cell.area == pytest.approx(np.pi * 200, rel=0.02)
