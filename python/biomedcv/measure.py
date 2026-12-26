"""Agreement between an area that was found and the true area, and image quality."""
from typing import NamedTuple, Optional

from . import _core
from ._input import mask as as_mask, real, spacing as as_spacing


class Counts(NamedTuple):
    """Counts of right and wrong pixels. A share is None if it has no meaning, for example without a true area."""
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int

    @property
    def sensitivity(self) -> Optional[float]:
        return _share(self.true_positive, self.false_negative)

    @property
    def specificity(self) -> Optional[float]:
        return _share(self.true_negative, self.false_positive)

    @property
    def precision(self) -> Optional[float]:
        return _share(self.true_positive, self.false_positive)

    @property
    def iou(self) -> float:
        value = _share(self.true_positive, self.false_positive + self.false_negative)
        return 1.0 if value is None else value


def _share(part, rest):
    return part / (part + rest) if part + rest else None


class BorderDistance(NamedTuple):
    largest: float        # Hausdorff distance
    percentile_95: float
    mean: float


def dice(found, truth):
    """1 means the same area, 0 means nothing in common."""
    return _core.dice(as_mask(found), as_mask(truth))


def counts(found, truth):
    """Right and wrong pixels, with sensitivity, specificity, precision and iou."""
    return Counts(*_core.counts(as_mask(found), as_mask(truth)))


def border_distance(found, truth, spacing=1.0):
    """Distances between two borders, for example in millimetres. None if one area is empty."""
    result = _core.border_distance(as_mask(found), as_mask(truth), as_spacing(spacing))
    return None if result is None else BorderDistance(*result)


def auc(score, truth):
    """Chance that a point inside the true area scores higher than a point outside. 0.5 is a guess."""
    return _core.auc(real(score), as_mask(truth))


def psnr(image, reference, value_range=255):
    """Peak signal-to-noise ratio in decibels."""
    return _core.psnr(real(image), real(reference), value_range)


def ssim(image, reference, value_range=255):
    """Structural similarity: 1 means equal images."""
    return _core.ssim(real(image), real(reference), value_range)
