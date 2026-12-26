"""MRI: the values have no fixed unit, so they are only compared inside one scan."""
import numpy as np

from . import _core


def tissues(volume, mask, classes=3):
    """Splits the area inside the mask by brightness: 1 is the darkest class.

    In a T1 scan of the brain these are fluid, grey matter and white matter.
    Returns the labels and a confidence from 0 to 1. Uneven brightness of the scanner is not corrected.
    Blur a noisy scan first, for example with biomedcv.volume.blur(volume, 0.7).
    """
    if mask.values.shape != volume.values.shape:
        raise ValueError("the sizes do not fit each other")
    inside = mask.values.astype(bool)
    values = volume.values[inside].astype(np.float32)
    if values.size == 0:
        raise ValueError("the mask is empty")
    low, high = np.percentile(values, (0.5, 99.5))
    scaled = np.clip((values - low) / max(high - low, 1e-9) * 255, 0, 255).round().astype(np.uint8)
    limits, confidence = _core.classes(scaled, classes)
    labels = np.zeros(volume.values.shape, np.uint8)
    labels[inside] = 1 + np.searchsorted(limits, scaled, side="left")
    return volume.with_values(labels), confidence
