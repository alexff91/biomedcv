import cv2
import numpy as np
import pytest

import biomedcv
from biomedcv.synth import make_case, make_cells


def cells(seed):
    return biomedcv.filter.blur(make_cells(seed, size=200, count=25, noise=0)[0], 1)


def rigid(shape, degrees, down, right):
    a, centre = np.deg2rad(degrees), (np.array(shape) - 1) / 2
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return np.column_stack([turn, centre + (down, right) - turn @ centre])


def inverse(m):
    back = np.linalg.inv(m[:, :2])
    return np.column_stack([back, -back @ m[:, 2]])


def worst_corner(found, truth, shape):
    corners = np.array([[r, c, 1] for r in (0, shape[0] - 1) for c in (0, shape[1] - 1)], float).T
    return np.hypot(*((found - truth) @ corners)).max()


@pytest.mark.parametrize("seed", range(10))
def test_known_rotation_and_shift(seed):
    rng, image = np.random.default_rng(seed), cells(seed)
    truth = rigid(image.shape, rng.uniform(-12, 12), *rng.uniform(-30, 30, 2))
    moving = 0.7 * biomedcv.warp(image, inverse(truth), outside=25) + 30 + rng.normal(0, 6, image.shape)
    fixed = image + rng.normal(0, 6, image.shape)
    found = biomedcv.align(fixed, moving)
    assert worst_corner(found.matrix, truth, image.shape) < 0.3
    assert found.error < 0.3
    result = biomedcv.warp(moving, found.matrix)
    inside = biomedcv.warp(np.ones_like(moving), found.matrix) > 0.99
    assert np.corrcoef(result[inside], fixed[inside])[0, 1] == pytest.approx(found.confidence, abs=0.02)


@pytest.mark.parametrize("seed", range(5))
def test_affine_agrees_with_opencv(seed):
    rng, image = np.random.default_rng(seed), cells(seed)
    truth = rigid(image.shape, 3, 4, -5)
    truth[:, :2] += rng.uniform(-0.04, 0.04, (2, 2))
    moving = biomedcv.warp(image, inverse(truth), outside=25)
    _, m = cv2.findTransformECC(image, moving, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
                                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 500, 1e-8), None, 5)
    theirs = np.array([[m[1, 1], m[1, 0], m[1, 2]], [m[0, 1], m[0, 0], m[0, 2]]])
    ours = biomedcv.align(image, moving, "affine").matrix
    assert worst_corner(ours, theirs, image.shape) < 1.5
    assert worst_corner(ours, truth, image.shape) < 0.3


def test_a_shift_there_and_back():
    a = cells(1)
    b = np.roll(a, (7, -4), (0, 1))
    there, back = biomedcv.align(a, b, "shift").matrix, biomedcv.align(b, a, "shift").matrix
    assert np.allclose(there[:, 2], (7, -4), atol=0.1) and np.allclose(there[:, 2], -back[:, 2], atol=0.1)


def test_different_sizes():
    a = cells(2)
    found = biomedcv.align(a[20:180, 30:170], a, "shift")
    assert np.allclose(found.matrix[:, 2], (20, 30), atol=0.1)


@pytest.mark.parametrize("seed", range(5))
def test_unrelated_images_get_low_confidence(seed):
    a, b = make_case(seed, 20).frames[0], make_case(seed + 50, 20).frames[0]
    try:
        assert biomedcv.align(a, b).confidence < 0.5
    except ValueError:
        pass  # "could not be aligned" is also a right answer
