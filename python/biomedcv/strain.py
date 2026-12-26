"""Strain: how much tissue is deformed. Stiff tissue is deformed less than soft tissue."""
import numpy as np

from . import _core


def _float(image):
    return np.asarray(image, dtype=np.float32)


def axial_strain(down):
    """Slope of the movement along depth. `down` holds one value for every pixel."""
    return _core.axial_strain(_float(down))


class StrainPool:
    """Combines strain from many pairs of frames into one map.

    Pressing and releasing give strain of opposite sign, so random errors cancel out.
    Strong presses count more than weak ones. `memory` below 1 forgets old pairs slowly.
    """

    def __init__(self, shape, memory=1.0):
        self._pool = _core.Pool(*shape, memory)

    def add(self, strain):
        """Add one strain image. Returns the typical strain of this pair."""
        return self._pool.add(_float(strain))

    def map(self, least=0.004):
        """Relative strain: 1 is ordinary tissue, 0 is not deformed. None if pressing was too weak."""
        return self._pool.map(least)


def outline(relative, share=0.7):
    """Mask of the largest area with less than `share` of the ordinary strain.

    It always answers with the largest area, even if that area is only noise.
    """
    return _core.outline(_float(relative), share)
