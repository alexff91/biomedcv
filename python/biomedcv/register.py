"""Alignment of two images of the same thing, for example two visits of one patient."""
from typing import NamedTuple

import numpy as np

from . import _core
from ._input import real


class Alignment(NamedTuple):
    matrix: np.ndarray  # 2 x 3: (row, column, 1) of the fixed image to (row, column) of the moving image
    confidence: float   # correlation after the alignment, at most 1. Do not trust low values
    error: float        # expected error at the worst corner, in pixels. Smooth images give large values
    overlap: float      # share of the fixed image that is covered


def align(fixed, moving, kind="rigid"):
    """Finds the movement that makes `moving` look like `fixed`.

    kind: "shift", "rigid" (shift and rotation) or "affine" (also scale and shear).
    The brightness may differ. The images must come from the same kind of scanner.
    """
    matrix, confidence, error, overlap = _core.align(real(fixed), real(moving), kind)
    return Alignment(np.array(matrix).reshape(2, 3), confidence, error, overlap)


def warp(image, matrix, shape=None, outside=0.0):
    """Moves an image. `warp(moving, align(fixed, moving).matrix, fixed.shape)` lies on top of `fixed`."""
    image = real(image)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (2, 3):
        raise ValueError("the matrix must be 2 x 3")
    return _core.warp(image, matrix.ravel().tolist(), *(shape or image.shape), outside)
