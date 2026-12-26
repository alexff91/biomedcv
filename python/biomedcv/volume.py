"""CT and MRI in three dimensions. All lengths are in millimetres.

A volume is a stack of slices: the first index is the slice, then row and column. For files read
with `biomedcv.io`, the first index usually runs from the feet to the head or back.
"""
from dataclasses import dataclass
from typing import NamedTuple, Optional, Tuple

import numpy as np

from . import _core, segment
from .measure import BorderDistance, Counts


@dataclass(frozen=True, eq=False)
class Volume:
    """Values with the distance between voxels. A mask is a volume that holds True and False."""
    values: np.ndarray
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    # 4 x 4: index to position in the patient, as in NIfTI. Kept so that results can be saved.
    affine: Optional[np.ndarray] = None

    def __post_init__(self):
        values, spacing = np.asarray(self.values), tuple(map(float, self.spacing))
        if values.ndim != 3 or values.dtype.kind not in "buif":
            raise TypeError("a volume needs three dimensions and must hold numbers")
        if values.size == 0 or len(spacing) != 3 or not all(0 < s < np.inf for s in spacing):
            raise ValueError("a volume must not be empty, and needs three positive distances")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "spacing", spacing)

    def with_values(self, values):
        """Other values at the same places."""
        if np.shape(values) != self.values.shape:
            raise ValueError("the sizes do not fit each other")
        return Volume(values, self.spacing, self.affine)

    @property
    def millilitres(self):
        """Volume of a mask."""
        return float(np.count_nonzero(self.values) * np.prod(self.spacing) / 1000)

    def __repr__(self):
        return f"Volume(size={self.values.shape}, spacing={self.spacing}, type={self.values.dtype})"


class Region(NamedTuple):
    label: int
    voxels: int
    millilitres: float
    centre: Tuple[float, float, float]  # millimetres from the first voxel
    bounds: Tuple[Tuple[int, int], ...]  # first index and last index + 1 for every direction
    mean: float                          # for example in Hounsfield units


class Alignment(NamedTuple):
    matrix: np.ndarray  # 3 x 4, millimetres in the fixed volume to millimetres in the moving volume
    confidence: float   # correlation after the alignment, at most 1. Do not trust low values
    error: float        # expected error at the worst corner, in millimetres
    overlap: float      # share of the fixed volume that is covered


def _real(v):
    return v.values.astype(np.float32, copy=False)


def _mask(v):
    return v.values.astype(bool, copy=False)


def _same(a, b):
    if a.values.shape != b.values.shape or not np.allclose(a.spacing, b.spacing, rtol=1e-4):
        raise ValueError("the volumes must have the same size and spacing (see biomedcv.volume.warp)")


def blur(volume, sigma):
    """Gaussian blur. `sigma` is in millimetres."""
    return volume.with_values(_core.blur3(_real(volume), volume.spacing, sigma))


def distance(mask):
    """Exact distance from every voxel inside the mask to the nearest voxel outside."""
    return mask.with_values(_core.distance3(_mask(mask), mask.spacing))


def _morph(mask, radius, what):
    return mask.with_values(_core.morph3(_mask(mask), mask.spacing, radius, what))


def shrink(mask, radius):
    """Removes a layer of `radius` millimetres from every area."""
    return _morph(mask, radius, "shrink")


def grow(mask, radius):
    """Adds a layer of `radius` millimetres to every area."""
    return _morph(mask, radius, "grow")


def open(mask, radius):  # noqa: A001 - the usual name of this operation
    """Removes small areas and thin bridges."""
    return _morph(mask, radius, "open")


def close(mask, radius):
    """Closes small gaps."""
    return _morph(mask, radius, "close")


def fill_holes(mask, by_slice=False):
    """Fills areas that are fully surrounded by the mask.

    by_slice: every slice alone. Use it when an organ is cut by the first or the last slice.
    """
    if by_slice:
        return mask.with_values(np.stack([segment.fill_holes(s) for s in _mask(mask)]))
    return _morph(mask, 0.0, "fill")


def label(mask, corners=True):
    """Numbers the connected areas. The largest is number 1. Returns the labels and the number of areas."""
    labels, count = _core.label3(_mask(mask), mask.spacing, corners)
    return mask.with_values(labels), count


def regions(labels, image=None):
    """Size in millilitres, place and mean value of every labelled area."""
    values = labels.values
    if values.dtype.kind not in "ui" or values.min() < 0:
        raise TypeError("labels must be whole numbers from 0")
    if image is None:
        image = labels.with_values(np.zeros(values.shape, np.float32))
    _same(labels, image)
    return [Region(*r[:4], tuple(r[4]), r[5]) for r in _core.regions3(values.astype(np.uint32, copy=False), _real(image), labels.spacing)]


def keep_large(mask, least_millilitres):
    """Removes areas smaller than `least_millilitres`."""
    labels, _ = label(mask)
    size = np.bincount(labels.values.ravel()) * np.prod(mask.spacing) / 1000
    good = size >= least_millilitres
    good[0] = False
    return mask.with_values(good[labels.values])


def resample(volume, spacing=1.0):
    """Changes the distance between voxels, for example to 1 mm in all directions."""
    new = (float(spacing),) * 3 if np.isscalar(spacing) else tuple(map(float, spacing))
    if volume.values.dtype == bool:
        size = tuple(int((n - 1) * a / b + 1e-6) + 1 for n, a, b in zip(volume.values.shape, volume.spacing, new))
        return warp(volume, np.eye(3, 4), Volume(np.broadcast_to(False, size), new, _scaled(volume, new)))
    return Volume(_core.resample3(_real(volume), volume.spacing, new), new, _scaled(volume, new))


def _scaled(volume, new):
    if volume.affine is None:
        return None
    affine = np.array(volume.affine, dtype=float)
    affine[:3, :3] *= np.array(new) / volume.spacing
    return affine


def align(fixed, moving, kind="rigid"):
    """Finds the movement that makes `moving` look like `fixed`, for example two scans of one patient.

    kind: "shift", "rigid" or "affine". The volumes may have different sizes and spacing.
    Both must come from the same kind of scan: this does not align CT with MRI.
    """
    matrix, confidence, error, overlap = _core.align3(_real(fixed), fixed.spacing, _real(moving), moving.spacing, kind)
    return Alignment(np.array(matrix), confidence, error, overlap)


def warp(volume, matrix, like, outside=0.0):
    """Moves a volume onto the voxels of `like`. Use outside=-1000 for CT. A mask stays a mask."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 4):
        raise ValueError("the matrix must be 3 x 4")
    values = _core.warp3(_real(volume), volume.spacing, matrix.tolist(), like.values.shape, like.spacing, outside)
    return like.with_values(values >= 0.5 if volume.values.dtype == bool else values)


def counts(found, truth):
    """Right and wrong voxels, with sensitivity, specificity, precision and iou."""
    _same(found, truth)
    a, b = _mask(found), _mask(truth)
    both, only_a, only_b = np.count_nonzero(a & b), np.count_nonzero(a & ~b), np.count_nonzero(~a & b)
    return Counts(both, only_a, only_b, a.size - both - only_a - only_b)


def dice(found, truth):
    """1 means the same area, 0 means nothing in common."""
    c = counts(found, truth)
    total = 2 * c.true_positive + c.false_positive + c.false_negative
    return 2 * c.true_positive / total if total else 1.0


def border_distance(found, truth):
    """Distances between two surfaces in millimetres. None if one area is empty."""
    _same(found, truth)
    result = _core.border_distance3(_mask(found), _mask(truth), found.spacing)
    return None if result is None else BorderDistance(*result)
