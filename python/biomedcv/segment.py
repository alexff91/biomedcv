"""Areas in an image: threshold, clean up, separate, count and describe."""
from typing import NamedTuple, Tuple

import numpy as np

from . import _core
from ._input import grey, mask as as_mask, real, spacing as as_spacing


class Threshold(NamedTuple):
    value: int
    confidence: float  # 0 to 1. Low values mean that there are no two clear groups of pixels


class Region(NamedTuple):
    label: int
    area: int                             # pixels
    centre: Tuple[float, float]           # row, column
    bounds: Tuple[int, int, int, int]     # first row, first column, last row + 1, last column + 1
    length: float                         # of the ellipse with the same shape
    width: float
    mean: float                           # mean value of the image inside the area


def otsu(image):
    """The value that separates dark and bright pixels best. Use it as `image > otsu(image).value`."""
    return Threshold(*_core.otsu(grey(image)))


def distance(mask, spacing=1.0):
    """Distance from every pixel inside the mask to the nearest pixel outside. Exact, not an estimate."""
    return _core.distance(as_mask(mask), as_spacing(spacing))


def shrink(mask, radius):
    """Removes a border of `radius` pixels from every area."""
    return _core.morph(as_mask(mask), radius, "shrink")


def grow(mask, radius):
    """Adds a border of `radius` pixels to every area."""
    return _core.morph(as_mask(mask), radius, "grow")


def open(mask, radius):  # noqa: A001 - the usual name of this operation
    """Removes small areas and thin bridges."""
    return _core.morph(as_mask(mask), radius, "open")


def close(mask, radius):
    """Closes small gaps."""
    return _core.morph(as_mask(mask), radius, "close")


def fill_holes(mask, largest=None):
    """Fills areas that are fully surrounded by the mask, or only those with at most `largest` pixels.

    The gap between three touching cells is a hole too, so do not fill before `split_touching`.
    """
    return _core.fill_holes(as_mask(mask), largest)


def label(mask, corners=True):
    """Numbers the connected areas 1, 2, 3 and so on. Returns the labels and the number of areas."""
    return _core.label(as_mask(mask), corners)


def split_touching(mask, least_distance=8):
    """Separates round objects that touch each other, such as cells.

    Two centres closer than `least_distance` pixels count as one object.
    Returns the labels and the number of objects.
    """
    return _core.split_touching(as_mask(mask), least_distance)


def find_cells(image, blur=1.5, least_radius=2, least_distance=8):
    """Finds bright round objects on a dark background, such as stained nuclei.

    Returns the labels, the number of objects and the confidence of the threshold (0 to 1).
    """
    smooth = _core.stretch(_core.blur(real(image), blur), 0, 100)
    limit = otsu(smooth)
    labels, count = split_touching(open(smooth > limit.value, least_radius), least_distance)
    return labels, count, limit.confidence


def regions(labels, image=None):
    """Size, place and shape of every labelled area."""
    labels = np.asarray(labels)
    if labels.dtype.kind not in "ui" or (labels.size and labels.min() < 0):
        raise TypeError("labels must be whole numbers from 0")
    image = np.zeros(labels.shape, np.float32) if image is None else real(image)
    return [Region(*r) for r in _core.regions(labels.astype(np.uint32, copy=False), image)]
