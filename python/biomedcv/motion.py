"""Movement between two images."""
from typing import NamedTuple

import numpy as np

from . import _core


class Motion(NamedTuple):
    """Movement on a grid. Point (i, j) lies at pixel (i * step, j * step)."""
    down: np.ndarray
    right: np.ndarray
    confidence: np.ndarray  # 0 to 1: how well the pattern was found again
    step: int


def _grey(image):
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise TypeError("images must be grey, 8-bit and two-dimensional")
    return image


def track(first, second, half=8, search=6, step=4):
    """Find where each block of `first` is in `second`.

    half: half size of a block, 8 means 17 x 17 pixels.
    search: largest movement that can be found, in pixels.
    step: distance between the points.
    """
    return Motion(*_core.track(_grey(first), _grey(second), half, search, step), step)


def fill_unsure(motion, start=0.5):
    """Points with low confidence take the movement of trusted neighbours."""
    down, right, confidence = _core.fill_unsure(motion.down, motion.right, motion.confidence, start)
    return Motion(down, right, confidence, motion.step)
