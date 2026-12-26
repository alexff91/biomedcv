"""Noise, speckle and contrast. The border of the image is repeated."""
from . import _core
from ._input import grey, real


def blur(image, sigma):
    """Gaussian blur. `sigma` is the width of the blur in pixels."""
    return _core.blur(real(image), sigma)


def median(image, radius=1):
    """Median of a square of 2 * radius + 1 pixels. Removes single wrong pixels and keeps edges."""
    return _core.median_filter(grey(image), radius)


def despeckle(image, radius=2, noise=None):
    """Reduces speckle and noise but keeps edges (local Wiener filter).

    `noise` is the variance of the noise. Without it, the mean local variance is used.
    For ultrasound, use the usual log-compressed image.
    """
    return _core.despeckle(real(image), radius, noise)


def stretch(image, low=1, high=99):
    """Turns any image (CT, MRI, 16-bit microscopy) into 8 bits. `low` and `high` are percentiles."""
    return _core.stretch(real(image), low, high)
