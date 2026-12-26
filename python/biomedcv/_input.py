"""Checks of the input, shared by all modules."""
import numpy as np


def grey(image):
    """An 8-bit image. Other types are refused, because a silent change of the values would hide errors."""
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype != np.uint8:
        raise TypeError("the image must be grey, 8-bit and two-dimensional (see biomedcv.stretch)")
    return image


def real(image):
    image = np.asarray(image)
    if image.ndim != 2 or image.dtype.kind not in "uifb":
        raise TypeError("the image must be two-dimensional and hold numbers")
    return image.astype(np.float32, copy=False)


def mask(image):
    image = np.asarray(image)
    if image.ndim != 2:
        raise TypeError("the mask must be two-dimensional")
    return image.astype(bool, copy=False)


def spacing(value):
    """One number for square pixels, or (height, width)."""
    return (float(value),) * 2 if np.isscalar(value) else tuple(map(float, value))
