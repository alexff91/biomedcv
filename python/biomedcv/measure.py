"""Agreement between an area that was found and the true area."""
import numpy as np

from . import _core


def dice(found, truth):
    """1 means the same area, 0 means nothing in common."""
    return _core.dice(np.asarray(found, dtype=bool), np.asarray(truth, dtype=bool))


def auc(score, truth):
    """Chance that a point inside the true area scores higher than a point outside. 0.5 is a guess."""
    return _core.auc(np.asarray(score, dtype=np.float32), np.asarray(truth, dtype=bool))
