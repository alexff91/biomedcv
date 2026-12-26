"""CT: values are Hounsfield units (air -1000, water 0, dense bone above 700).

The areas come from simple rules, not from a trained model. Check the result by eye.
Not for diagnosis.
"""
import numpy as np

from . import volume as vol

WINDOWS = {"lung": (-600, 1500), "soft": (40, 400), "bone": (400, 1800), "brain": (40, 80)}


def window(volume, centre="soft", width=None):
    """8-bit values for viewing. `centre` is a name (lung, soft, bone, brain) or a number with `width`."""
    if width is None:
        if centre not in WINDOWS:
            raise ValueError(f"unknown window, use one of {sorted(WINDOWS)} or give centre and width")
        centre, width = WINDOWS[centre]
    if not width > 0:
        raise ValueError("the width must be positive")
    values = (volume.values.astype(np.float32) - (centre - width / 2)) / width
    return volume.with_values((np.clip(values, 0, 1) * 255).round().astype(np.uint8))


def _check(volume):
    low = float(volume.values.min())
    if low > -500:
        raise ValueError(f"the lowest value is {low:.0f}: this does not look like CT in Hounsfield units with air")


def body(volume, limit=-300):
    """Mask of the patient without the table and the air around, with the lungs inside."""
    _check(volume)
    tissue = vol.open(volume.with_values(volume.values > limit), 1.5 * max(volume.spacing[1:]))
    labels, count = vol.label(tissue, corners=False)
    if count == 0:
        return volume.with_values(np.zeros(volume.values.shape, bool))
    return vol.fill_holes(volume.with_values(labels.values == 1), by_slice=True)


def lungs(volume, limit=-400, least_millilitres=20):
    """Mask of the air-filled lungs with the vessels inside. The windpipe can be included.

    Dense areas such as fluid or a large tumour are missed, because they are not dark.
    """
    air = volume.with_values(body(volume).values & (volume.values < limit))
    parts = vol.keep_large(vol.open(air, 1.0 * max(volume.spacing[1:])), least_millilitres)
    # Gas in the bowel is empty (about -1000). Lungs hold blood and tissue too.
    labels, count = vol.label(parts)
    good = [k for k in range(1, count + 1) if np.median(volume.values[labels.values == k]) > -940]
    return vol.fill_holes(vol.close(volume.with_values(np.isin(labels.values, good)), 6.0), by_slice=True)


def dense(volume, limit=180, least_millilitres=2):
    """Mask of dense areas: the outer layer of bone, metal, calcium, and blood with contrast agent.

    These cannot be told apart by density alone. In a scan with contrast agent the heart is included.
    """
    _check(volume)
    bright = volume.with_values(body(volume).values & (volume.values > limit))
    return vol.fill_holes(vol.keep_large(bright, least_millilitres), by_slice=True)
