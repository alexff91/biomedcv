"""The promise of this library: where it is sure, it is right more often."""
import numpy as np
import pytest

import biomedcv
from biomedcv import segment
from biomedcv.synth import make_case


@pytest.mark.parametrize("seed", range(8))
def test_trusted_points_have_smaller_errors(seed):
    case = make_case(seed, 0)  # as much noise as signal
    found = biomedcv.track(case.frames[0], case.frames[-1])
    error = np.abs(found.down - case.displacement[::4, ::4])[4:-4, 4:-4].ravel()
    order = np.argsort(-found.confidence[4:-4, 4:-4].ravel())
    n = len(order)
    assert error[order[:n // 4]].mean() < 0.7 * error[order[-n // 4:]].mean()


def test_more_noise_gives_less_confidence():
    mean = [biomedcv.track(*make_case(3, noise).frames[[0, -1]]).confidence.mean() for noise in (30, 10, 0)]
    assert mean[0] > mean[1] > mean[2]


def test_threshold_knows_when_there_are_no_two_groups():
    rng = np.random.default_rng(0)
    one = np.clip(rng.normal(120, 20, (90, 90)), 0, 255).astype(np.uint8)
    two = one.copy()
    two[:, 45:] = np.clip(rng.normal(220, 10, (90, 45)), 0, 255)
    assert segment.otsu(two).confidence > 0.85 > 0.7 > segment.otsu(one).confidence


@pytest.mark.parametrize("seed", range(6))
def test_filling_never_makes_noise_worse(seed):
    case = make_case(seed, 0)
    found = biomedcv.track(case.frames[0], case.frames[-1])
    error = lambda m: np.abs(m.down - case.displacement[::4, ::4])[4:-4, 4:-4].mean()
    assert error(biomedcv.fill_unsure(found, 0.2)) < error(found)
