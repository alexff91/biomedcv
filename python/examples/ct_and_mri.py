"""Lungs in a real CT and tissues in a real MRI, compared with reference masks.

    pip install "biomedcv[files]" nilearn
    python ct_and_mri.py ct.nii.gz organs.nii.gz

The CT is `tests/reference_files/example_ct_sm.nii.gz` of the TotalSegmentator project, and the
organs are `example_seg.nii.gz` from the same folder (made by their model, lobes 10 to 14).
The MRI is the average brain (MNI152) that comes with nilearn, with its tissue maps.
"""
import sys
from pathlib import Path

import numpy as np

from biomedcv import ct, io, mri, volume as vol


def lungs(scan_path, organs_path):
    scan, organs = io.read_nifti(scan_path), io.read_nifti(organs_path)
    truth, found = scan.with_values(np.isin(organs.values, range(10, 15))), ct.lungs(scan)
    far = vol.border_distance(found, truth)
    print(f"Lungs: Dice {vol.dice(found, truth):.2f}, {found.millilitres:.0f} ml, reference {truth.millilitres:.0f} ml, "
          f"mean distance of the surfaces {far.mean:.1f} mm\n")


def brain():
    import nilearn
    files = str(Path(nilearn.__file__).parent / "datasets/data/mni_icbm152_{}_tal_nlin_sym_09a_converted.nii.gz")
    scan, grey, white = (io.read_nifti(files.format(k)) for k in ("t1", "gm", "wm"))
    mask = scan.with_values(grey.values.astype(int) + white.values > 127)
    is_white = white.values > grey.values
    rng = np.random.default_rng(0)
    print("| Added noise | Blur before | Dice, grey matter | Dice, white matter | Confidence |\n|---|---|---|---|---|")
    bright = np.percentile(scan.values[mask.values], 99)
    for noise in (0, 0.05, 0.1):
        noisy = scan.with_values(scan.values + rng.normal(0, noise * bright, scan.values.shape).astype(np.float32))
        for sigma in (0, 1.0):
            labels, confidence = mri.tissues(vol.blur(noisy, sigma) if sigma else noisy, mask, classes=2)
            g = vol.dice(labels.with_values(labels.values == 1), mask.with_values(mask.values & ~is_white))
            w = vol.dice(labels.with_values(labels.values == 2), mask.with_values(mask.values & is_white))
            print(f"| {noise:.0%} | {f'{sigma:.0f} mm' if sigma else 'no'} | {g:.2f} | {w:.2f} | {confidence:.2f} |")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        lungs(*sys.argv[1:])
    brain()
