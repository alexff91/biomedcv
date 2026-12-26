"""Three-dimensional functions against SciPy, with different distances between voxels."""
import numpy as np
import pytest
from scipy import ndimage

import biomedcv
from biomedcv import volume as vol
from biomedcv.volume import Volume


@pytest.fixture(params=range(10))
def rng(request):
    return np.random.default_rng(request.param)


def blobs(rng, size=None, spacing=None):
    size = size or tuple(rng.integers(1, 26, 3))
    values = ndimage.gaussian_filter(rng.normal(size=size), rng.uniform(0.3, 2)) > rng.uniform(-0.05, 0.1)
    return Volume(values, spacing or tuple(rng.uniform(0.5, 4, 3)))


def outside_distance(mask):
    if mask.values.all():
        return np.full(mask.values.shape, np.inf)
    return ndimage.distance_transform_edt(mask.values, sampling=mask.spacing)


def test_blur(rng):
    a = Volume(rng.normal(size=tuple(rng.integers(1, 25, 3))).astype(np.float32), tuple(rng.uniform(0.5, 4, 3)))
    sigma = rng.uniform(1, 3)
    theirs = ndimage.gaussian_filter(a.values.astype(float), [sigma / s for s in a.spacing], mode="nearest", truncate=4)
    assert np.allclose(vol.blur(a, sigma).values, theirs, atol=1e-4)


def test_distance_and_shapes(rng):
    m, radius = blobs(rng), rng.uniform(0.5, 5)
    assert np.allclose(vol.distance(m).values, outside_distance(m))
    grown = outside_distance(m.with_values(~m.values)) <= radius
    shrunk = outside_distance(m) > radius
    assert np.array_equal(vol.grow(m, radius).values, grown)
    assert np.array_equal(vol.shrink(m, radius).values, shrunk)
    assert np.array_equal(vol.close(m, radius).values, outside_distance(m.with_values(grown)) > radius)
    assert np.array_equal(vol.open(m, radius).values, outside_distance(m.with_values(~shrunk)) <= radius)


def test_fill_holes(rng):
    m = blobs(rng)
    assert np.array_equal(vol.fill_holes(m).values, ndimage.binary_fill_holes(m.values))
    by_slice = np.stack([ndimage.binary_fill_holes(s) for s in m.values])
    assert np.array_equal(vol.fill_holes(m, by_slice=True).values, by_slice)


@pytest.mark.parametrize("corners", [False, True])
def test_label_and_regions(rng, corners):
    m = blobs(rng)
    image = m.with_values(rng.normal(size=m.values.shape).astype(np.float32))
    labels, count = vol.label(m, corners)
    theirs, expected = ndimage.label(m.values, np.ones((3, 3, 3)) if corners else None)
    assert count == expected
    assert len(np.unique(np.stack([labels.values.ravel(), theirs.ravel()]), axis=1).T) == count + (~m.values).any()
    found = vol.regions(labels, image)
    assert [r.voxels for r in found] == sorted((r.voxels for r in found), reverse=True)
    for r in found:
        inside = labels.values == r.label
        assert r.voxels == inside.sum() and r.mean == pytest.approx(image.values[inside].mean(), abs=1e-5)
        assert r.millilitres == pytest.approx(inside.sum() * np.prod(m.spacing) / 1000)
        assert r.centre == pytest.approx(tuple(np.array(ndimage.center_of_mass(inside)) * m.spacing))
        assert r.bounds == tuple((s.start, s.stop) for s in ndimage.find_objects(inside.astype(int))[0])


def test_border_distance(rng):
    a = blobs(rng, (12, 14, 13), (2.5, 0.8, 1.1))
    b = blobs(rng, (12, 14, 13), (2.5, 0.8, 1.1))
    edge = lambda m: np.argwhere(m & ~ndimage.binary_erosion(m)) * a.spacing
    p, q = edge(a.values), edge(b.values)
    gap = np.linalg.norm(p[:, None] - q[None], axis=-1)
    both = np.concatenate([gap.min(1), gap.min(0)])
    ours = vol.border_distance(a, b)
    assert tuple(ours) == pytest.approx((both.max(), np.percentile(both, 95), both.mean()))


def test_warp(rng):
    a = Volume(ndimage.gaussian_filter(rng.normal(size=(14, 20, 18)), 1.5).astype(np.float32), (3, 1, 1.5))
    like = Volume(np.zeros((9, 11, 12)), (2, 1.7, 1))
    matrix = np.eye(3, 4) + rng.normal(size=(3, 4)) * [0.05, 0.05, 0.05, 2]
    to_index = np.diag(1 / np.array(a.spacing))
    theirs = ndimage.affine_transform(a.values.astype(float), to_index @ matrix[:, :3] @ np.diag(like.spacing),
                                      to_index @ matrix[:, 3], like.values.shape, order=1, cval=-9)
    ours = vol.warp(a, matrix, like, outside=-9).values
    inside = (ours != -9) & (theirs != -9)
    assert np.allclose(ours[inside], theirs[inside], atol=1e-5) and ((ours == -9) == (theirs == -9)).mean() > 0.98


def head(seed, size=(40, 70, 64), spacing=(3, 1.5, 1.5)):
    """A made-up head: a skull and structures inside, without any symmetry."""
    rng = np.random.default_rng(seed)
    place = np.stack(np.mgrid[tuple(slice(0, n) for n in size)], -1) * spacing
    middle = (np.array(size) - 1) * spacing / 2
    far = np.linalg.norm((place - middle) / (0.42 * np.array(size) * spacing), axis=-1)
    values = np.where(far < 1, 90.0, 0) + np.where((far > 0.9) & (far < 1), 90, 0)
    for _ in range(12):
        centre, radius = middle + rng.uniform(-28, 28, 3), rng.uniform(5, 13)
        values[np.linalg.norm(place - centre, axis=-1) < radius] = rng.uniform(20, 160)
    return Volume(ndimage.gaussian_filter(values, 0.7).astype(np.float32), spacing)


def turned(volume, degrees, shift):
    a, b, c = np.deg2rad(degrees)
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    turn, centre = x @ y @ z, (np.array(volume.values.shape) - 1) * volume.spacing / 2
    return np.column_stack([turn, centre + shift - turn @ centre])


def worst_corner(found, truth, v):
    length = (np.array(v.values.shape) - 1) * v.spacing
    corners = np.array([[a, b, c, 1] for a in (0, length[0]) for b in (0, length[1]) for c in (0, length[2])]).T
    return np.linalg.norm((found - truth) @ corners, axis=0).max()


@pytest.mark.parametrize("seed", range(6))
def test_two_scans_of_one_head(seed):
    rng, fixed = np.random.default_rng(seed), head(seed)
    truth = turned(fixed, rng.uniform(-14, 14, 3), rng.uniform(-20, 20, 3))
    back = np.linalg.inv(np.vstack([truth, [0, 0, 0, 1]]))[:3]
    moving = vol.warp(fixed, back, Volume(np.zeros((60, 60, 70)), (2, 1.8, 1.5)))
    moving = moving.with_values(0.7 * moving.values + 12 + rng.normal(0, 5, moving.values.shape))
    noisy = fixed.with_values(fixed.values + rng.normal(0, 5, fixed.values.shape))
    found = vol.align(noisy, moving)
    assert worst_corner(found.matrix, truth, fixed) < 0.5
    assert worst_corner(found.matrix, truth, fixed) < 4 * found.error < 2


def test_something_new_between_two_scans():
    fixed = head(3)
    truth = turned(fixed, (4, -3, 5), (3, 6, -4))
    moving = vol.warp(fixed, np.linalg.inv(np.vstack([truth, [0, 0, 0, 1]]))[:3], fixed)
    changed = moving.values.copy()
    changed[14:24, 25:45, 20:36] = 250
    assert worst_corner(vol.align(fixed, fixed.with_values(changed)).matrix, truth, fixed) < 0.5


def test_affine():
    fixed = head(5)
    truth = turned(fixed, (2, 3, -2), (2, -3, 4))
    truth[:, :3] = truth[:, :3] @ np.array([[1.05, 0.02, 0], [0, 0.96, 0.01], [0.02, 0, 1.03]])
    moving = vol.warp(fixed, np.linalg.inv(np.vstack([truth, [0, 0, 0, 1]]))[:3], fixed)
    assert worst_corner(vol.align(fixed, moving, "affine").matrix, truth, fixed) < 0.6


def test_resample():
    a = head(1)
    even = vol.resample(a, 1.5)
    assert even.spacing == (1.5, 1.5, 1.5) and even.values.shape == (79, 70, 64)
    assert np.allclose(even.values[::2], a.values, atol=1e-3)
    ball = Volume(np.linalg.norm(np.stack(np.mgrid[0:20, 0:40, 0:40], -1) * (3, 1.5, 1.5) - 29, axis=-1) < 20, (3, 1.5, 1.5))
    fine = vol.resample(ball, 1)
    assert fine.values.dtype == bool and fine.millilitres == pytest.approx(ball.millilitres, rel=0.03)


def test_scores_and_small_areas():
    a, b = np.zeros((2, 4, 4), bool), np.zeros((2, 4, 4), bool)
    a[0, :2], b[0, 1:3] = True, True
    a, b = Volume(a, (10, 5, 5)), Volume(b, (10, 5, 5))
    assert vol.dice(a, b) == 0.5 and a.millilitres == 2 and vol.counts(a, b).iou == 1 / 3
    assert vol.dice(a.with_values(a.values & False), a.with_values(a.values & False)) == 1
    two = np.zeros((3, 9, 9), bool)
    two[1, 1:5, 1:5], two[1, 7, 7] = True, True
    assert vol.keep_large(Volume(two, (10, 10, 10)), 5).values.sum() == 16
    assert vol.border_distance(a, a.with_values(a.values & False)) is None


def test_wrong_volumes_are_an_error():
    good = Volume(np.zeros((9, 9, 9)))
    for call in (lambda: Volume(np.zeros((3, 3))), lambda: Volume(np.array([[["a"]]])), lambda: vol.regions(good)):
        with pytest.raises(TypeError):
            call()
    for call in (lambda: Volume(np.zeros((0, 3, 3))), lambda: Volume(np.zeros((3, 3, 3)), (1, 0, 1)),
                 lambda: good.with_values(np.zeros((2, 2, 2))), lambda: vol.dice(good, Volume(np.zeros((9, 9, 9)), (2, 1, 1))),
                 lambda: vol.grow(good, -1), lambda: vol.blur(good, 0), lambda: vol.align(good, good),
                 lambda: vol.align(good, good, "turn"), lambda: vol.warp(good, np.eye(4), good),
                 lambda: vol.resample(good, 0), lambda: vol.align(good, Volume(np.full((9, 9, 9), np.nan)))):
        with pytest.raises(ValueError):
            call()
