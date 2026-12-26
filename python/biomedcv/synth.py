"""Synthetic ultrasound-like frames with a known movement, for tests and comparisons.

Tissue is a cloud of random point scatterers. The probe is at the top (row 0) and
does not move. When the tissue is compressed, every scatterer moves towards the
probe. A stiff round inclusion deforms less than the tissue around it.

This is a kinematic model: the strain is prescribed, not solved from mechanics.
"""
from dataclasses import dataclass

import numpy as np

SIZE = 160            # image height and width in pixels
PSF_AXIAL = 1.5       # blur along depth, pixels (standard deviation)
PSF_LATERAL = 2.5     # blur across the beam
CARRIER = 0.22        # cycles per pixel of the ultrasound wave along depth
SCATTERERS = 5 * SIZE * SIZE // 4
DYNAMIC_RANGE_DB = 50


@dataclass
class Case:
    frames: np.ndarray        # (time, row, column), uint8. Frame 0 is tissue at rest
    displacement: np.ndarray  # true axial movement from frame 0 to the last frame, pixels
    inclusion: np.ndarray     # True inside the stiff area, in frame 0


def _strain_shape(centre, radius, stiffness):
    """Relative strain: 1 in normal tissue, 1/stiffness in the inclusion."""
    rows, cols = np.mgrid[0:SIZE, 0:SIZE]
    mask = (rows - centre[0]) ** 2 + (cols - centre[1]) ** 2 <= radius ** 2
    return np.where(mask, 1.0 / stiffness, 1.0), mask


def _render(rows, cols, amplitude, noise_level, rng):
    """Draw the scatterers, blur them with a pulse, add noise, log-compress."""
    grid = np.zeros((SIZE, SIZE), complex)
    r0, c0 = np.floor(rows).astype(int), np.floor(cols).astype(int)
    fr, fc = rows - r0, cols - c0
    # Each scatterer is shared between its four nearest pixels (bilinear weights).
    # Its phase is kept exactly, so sub-pixel movement is visible in the image.
    phase = np.exp(-2j * np.pi * CARRIER * rows)
    for dr, wr in ((0, 1 - fr), (1, fr)):
        for dc, wc in ((0, 1 - fc), (1, fc)):
            r, c = r0 + dr, c0 + dc
            ok = (r >= 0) & (r < SIZE) & (c >= 0) & (c < SIZE)
            np.add.at(grid, (r[ok], c[ok]), (amplitude * phase * wr * wc)[ok])
    fy = np.fft.fftfreq(SIZE)[:, None]
    fx = np.fft.fftfreq(SIZE)[None, :]
    pulse = np.exp(-2 * np.pi ** 2 * ((fy * PSF_AXIAL) ** 2 + (fx * PSF_LATERAL) ** 2))
    signal = np.fft.ifft2(np.fft.fft2(grid) * pulse)
    rms = np.sqrt(np.mean(np.abs(signal) ** 2))
    noise = rng.normal(size=(2, SIZE, SIZE)) * noise_level * rms / np.sqrt(2)
    envelope = np.abs(signal + noise[0] + 1j * noise[1]) / rms
    decibel = 20 * np.log10(envelope + 1e-6)
    scaled = (decibel - 10 + DYNAMIC_RANGE_DB) / DYNAMIC_RANGE_DB
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8)


def make_case(seed, snr_db, max_strain=0.02, stiffness=4.0, n_frames=11, strains=None):
    """One slow press, or any list of `strains`, one value for each frame."""
    rng = np.random.default_rng(seed)
    centre = rng.uniform(55, 105, size=2)
    radius = rng.uniform(16, 26)
    shape, mask = _strain_shape(centre, radius, stiffness)
    # Displacement is the sum of strain from the probe down to each depth.
    unit = -np.cumsum(shape, axis=0)

    pad = 6
    rows = rng.uniform(0, SIZE + pad, SCATTERERS)
    cols = rng.uniform(0, SIZE - 1, SCATTERERS)
    amplitude = rng.normal(size=SCATTERERS)
    r = np.minimum(rows, SIZE - 1).astype(int)
    unit_at = unit[r, np.round(cols).astype(int)] - np.maximum(rows - SIZE + 1, 0)

    noise_level = 0.0 if snr_db is None else 10 ** (-snr_db / 20)
    frames = [
        _render(rows + s * unit_at, cols, amplitude, noise_level, rng)
        for s in (np.linspace(0, max_strain, n_frames) if strains is None else strains)
    ]
    return Case(np.stack(frames), max_strain * unit, mask)


def make_cells(seed, count=60, size=512, radius=(9, 15), touching=0.4, noise=12):
    """Cells as in fluorescence microscopy: bright, slightly oval, some of them touching.

    Returns the image (uint8) and the true labels. `touching` is the share of cells that are
    placed next to another cell.
    """
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[0:size, 0:size]
    labels, light, cells = np.zeros((size, size), np.int32), np.zeros((size, size)), []
    for _ in range(100 * count):
        if len(cells) == count:
            break
        big = rng.uniform(*radius)
        if cells and rng.random() < touching:
            y0, x0, near = cells[rng.integers(len(cells))]
            turn = rng.uniform(0, 2 * np.pi)
            gap = 0.92 * (near + big)
            y, x = y0 + gap * np.sin(turn), x0 + gap * np.cos(turn)
        else:
            y, x = rng.uniform(20, size - 20, 2)
        if not (20 < y < size - 20 and 20 < x < size - 20):
            continue
        if any(np.hypot(y - a, x - b) < 0.9 * (big + s) for a, b, s in cells):
            continue
        angle, flat = rng.uniform(0, np.pi), rng.uniform(0.8, 1)
        u = (r - y) * np.cos(angle) + (c - x) * np.sin(angle)
        v = (c - x) * np.cos(angle) - (r - y) * np.sin(angle)
        far = np.hypot(u / big, v / (big * flat))
        new = (far <= 1) & (labels == 0)
        cells.append((y, x, big))
        labels[new] = len(cells)
        light[new] = rng.uniform(110, 190) * (1 - 0.25 * far[new] ** 2)
    blurred = np.fft.ifft2(np.fft.fft2(light) * np.exp(-2 * (np.pi * 1.2) ** 2 * (
        np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None] ** 2))).real
    return np.clip(blurred + 25 + rng.normal(0, noise, light.shape), 0, 255).astype(np.uint8), labels
