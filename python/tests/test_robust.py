"""Strange input must give a clear error or a sensible answer, never a crash."""
import numpy as np
import pytest

import biomedcv
from biomedcv import filter as bf, measure, segment

SIZES = [(1, 1), (1, 9), (9, 1), (2, 2), (17, 3)]


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("value", [0, 1, 255])
def test_tiny_and_flat_images(size, value):
    a = np.full(size, value, np.uint8)
    assert np.allclose(bf.blur(a, 3), value, atol=1e-3)
    assert (bf.median(a, 5) == value).all() and np.allclose(bf.despeckle(a), value, atol=1e-3)
    assert (bf.stretch(a) == 0).all()
    assert segment.otsu(a).confidence == 0 and not (a > segment.otsu(a).value).any()
    m = a > 0
    assert segment.label(m)[1] == segment.split_touching(m)[1] == int(value > 0)
    assert (segment.fill_holes(m) == m).all() and len(segment.regions(segment.label(m)[0])) == int(value > 0)
    assert measure.dice(m, m) == 1 and measure.counts(m, m).iou == 1
    found = biomedcv.track(a, a)
    assert (found.down == 0).all() and (found.confidence == 0).all()


@pytest.mark.parametrize("size", [(0, 0), (0, 5), (5, 0)])
def test_empty_images_are_an_error(size):
    a = np.zeros(size, np.uint8)
    for call in (lambda: bf.blur(a, 1), lambda: bf.median(a), lambda: segment.otsu(a), lambda: segment.label(a),
                 lambda: segment.distance(a), lambda: biomedcv.track(a, a), lambda: measure.ssim(a, a)):
        with pytest.raises(ValueError):
            call()


def test_wrong_types_are_an_error():
    colour, small = np.zeros((9, 9, 3), np.uint8), np.zeros((9, 9))
    for call in (lambda: bf.blur(colour, 1), lambda: segment.label(colour), lambda: bf.median(small),
                 lambda: segment.otsu(small), lambda: bf.blur(np.array([["a"]]), 1), lambda: segment.regions(small - 1)):
        with pytest.raises(TypeError):
            call()


def test_wrong_options_are_an_error():
    a, m = np.zeros((20, 20), np.uint8), np.ones((20, 20), bool)
    for call in (lambda: bf.blur(a, -1), lambda: bf.median(a, 0), lambda: bf.stretch(a, 50, 50), lambda: bf.despeckle(a, 2, -1),
                 lambda: segment.distance(m, 0), lambda: segment.grow(m, -1), lambda: segment.grow(m, float("nan")),
                 lambda: segment.split_touching(m, 0), lambda: biomedcv.align(a, a, "turn"), lambda: biomedcv.warp(a, np.eye(3)),
                 lambda: measure.psnr(a, a, 0), lambda: measure.dice(m, m[:5]), lambda: measure.border_distance(m, m[:5]),
                 lambda: measure.counts(m, m.reshape(10, 40))):
        with pytest.raises(ValueError):
            call()


def test_views_and_other_memory_orders():
    a = np.random.default_rng(0).integers(0, 255, (60, 80), dtype=np.uint8)
    for view in (a[::2, ::3], a.T, np.asfortranarray(a), a[::-1]):
        assert np.array_equal(bf.median(view), bf.median(view.copy(order="C")))


def test_the_input_is_never_changed():
    a = np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)
    before = a.copy()
    biomedcv.track(a, a), bf.median(a), bf.stretch(a), segment.split_touching(a > 99), biomedcv.align(a, a)
    assert np.array_equal(a, before)


def test_values_that_are_not_numbers():
    a = np.random.default_rng(0).normal(size=(64, 64))
    a[3, 3] = np.nan
    assert bf.stretch(a)[3, 3] == 0
    with pytest.raises(ValueError):
        biomedcv.align(a, a)


def test_the_same_input_gives_the_same_answer():
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 255, (2, 90, 90), dtype=np.uint8)
    one, two = biomedcv.track(a, b), biomedcv.track(a, b)
    assert all(np.array_equal(x, y) for x, y in zip(one[:3], two[:3]))
    smooth = bf.blur(a, 3)
    assert np.array_equal(biomedcv.align(smooth, smooth[::-1]).matrix, biomedcv.align(smooth, smooth[::-1]).matrix)
