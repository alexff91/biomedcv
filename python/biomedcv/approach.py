"""Is an object coming closer, and when would it arrive?

An object that approaches grows in the image. The growth gives the time to contact without
knowing the size of the object, its distance or the camera. The speed is assumed constant.
"""
from typing import NamedTuple, Optional, Tuple

import numpy as np

from . import _core
from .motion import track


class Growth(NamedTuple):
    rate: float    # 0.02 means 2% larger, negative means smaller
    error: float   # standard error of the rate
    down: float    # movement of the centre
    right: float
    points: int

    def frames_to_contact(self, frames=1) -> Optional[Tuple[float, float, float]]:
        """Earliest, most likely and latest time in frames, or None if it is not clearly approaching."""
        margin = 2 * self.error
        if self.rate <= margin:
            return None
        return frames / (self.rate + margin), frames / self.rate, frames / (self.rate - margin)


def growth(motion, area, trust=0.6):
    """Growth of an area (top, left, height, width) from a result of `track`."""
    return Growth(*_core.growth(motion.down, motion.right, motion.confidence, motion.step, tuple(map(float, area)), trust))


class Watch:
    """Follows one object in a video. The first area comes from you or from any detector.

    `update` returns the time to contact in frames (earliest, most likely, latest) or None.
    """

    def __init__(self, frame, area, memory=10, search=12):
        self.previous, self.area = np.asarray(frame), tuple(map(float, area))
        self.memory, self.search = memory, search
        self.rates, self.errors = [], []

    def update(self, frame):
        top, left, height, width = self.area
        frame = np.asarray(frame)
        # Only the part of the image around the object is searched.
        margin = self.search + 9
        r0, c0 = max(0, int(top) - margin), max(0, int(left) - margin)
        r1, c1 = int(top + height) + margin, int(left + width) + margin
        step = max(2, int(min(height, width) // 24))
        found = track(self.previous[r0:r1, c0:c1], frame[r0:r1, c0:c1], search=self.search, step=step)
        g = growth(found, (top - r0, left - c0, height, width))
        scale = 1 + g.rate
        self.area = (top + g.down - height * g.rate / 2, left + g.right - width * g.rate / 2, height * scale, width * scale)
        self.previous = frame
        self.rates = (self.rates + [g.rate])[-self.memory:]
        self.errors = (self.errors + [g.error])[-self.memory:]
        return self.contact()

    def contact(self):
        """Combines the last growth values. With constant speed 1 / rate falls by one every frame."""
        n = len(self.rates)
        if n < 3:
            return None
        rates, errors = np.array(self.rates), np.array(self.errors)
        mean = rates.mean()
        # Errors of neighbouring frames are alike (the same pattern is matched again),
        # so averaging does not make them smaller.
        error = max(errors.mean(), np.std(np.diff(rates), ddof=1) / np.sqrt(2))
        if mean <= 2 * error:
            return None
        late = (n - 1) / 2  # the mean describes the middle of the window
        return tuple(max(0.0, 1 / (mean + k * error) - late) for k in (2, 0, -2))
