import numpy as np
import pytest

import biomedcv
from biomedcv.synth import make_case


def pattern(seed=0, size=96):
    return np.random.default_rng(seed).integers(0, 255, (size, size), dtype=np.uint8)


def test_track_finds_a_known_movement():
    first = pattern()
    found = biomedcv.track(first, np.roll(first, (3, -2), (0, 1)))
    inner = (slice(6, -6), slice(6, -6))
    assert np.allclose(found.down[inner], 3, atol=0.1)
    assert np.allclose(found.right[inner], -2, atol=0.1)
    assert found.confidence[inner].min() > 0.99
    assert found.step == 4 and found.down.shape == (24, 24)


def test_noise_lowers_confidence():
    first = pattern()
    assert biomedcv.track(first, pattern(1)).confidence.mean() < 0.5


def test_fill_keeps_trusted_points_and_repairs_the_rest():
    down, right = np.full((20, 20), 2, np.float32), np.zeros((20, 20), np.float32)
    confidence = np.full((20, 20), 0.95, np.float32)
    down[5:12, 5:12], confidence[5:12, 5:12] = -6, 0.1
    filled = biomedcv.fill_unsure(biomedcv.Motion(down, right, confidence, 4))
    assert np.abs(filled.down - 2).max() < 0.8


def test_strain_is_the_slope_along_depth():
    down = np.repeat(-0.01 * np.arange(80, dtype=np.float32)[:, None], 70, axis=1)
    assert np.allclose(biomedcv.axial_strain(down)[20:-20], -0.01, atol=1e-5)


def test_strain_agrees_with_opencv():
    cv2 = pytest.importorskip("cv2")
    down = cv2.GaussianBlur(np.random.default_rng(3).normal(size=(90, 70)).astype(np.float32), (0, 0), 3)
    x = np.arange(-10, 11, dtype=np.float32)
    slope = cv2.filter2D(down, -1, (x / (x ** 2).sum()).reshape(-1, 1), borderType=cv2.BORDER_REPLICATE)
    assert np.allclose(biomedcv.axial_strain(down), cv2.blur(slope, (9, 9), borderType=cv2.BORDER_REPLICATE), atol=1e-5)


def test_pool_and_outline_with_the_true_movement():
    case = make_case(1, None)
    pool = biomedcv.StrainPool(case.inclusion.shape)
    assert pool.map() is None
    pool.add(biomedcv.axial_strain(case.displacement))
    pool.add(-biomedcv.axial_strain(case.displacement))
    relative = pool.map()
    assert biomedcv.dice(biomedcv.outline(relative), case.inclusion) > 0.85
    assert biomedcv.auc(-relative, case.inclusion) > 0.95


def test_wrong_input_is_an_error():
    with pytest.raises(TypeError):
        biomedcv.track(np.zeros((50, 50)), np.zeros((50, 50)))
    with pytest.raises(ValueError):
        biomedcv.track(pattern(size=50), pattern(size=60))
    with pytest.raises(ValueError):
        biomedcv.track(pattern(), pattern(), step=0)
    with pytest.raises(ValueError):
        biomedcv.StrainPool((10, 10))
