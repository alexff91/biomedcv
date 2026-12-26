"""How well are two scans of one patient aligned? Real CT and MRI, moved by a known amount.

    pip install "biomedcv[files]" SimpleITK nilearn
    python align_volumes.py path/to/ct.nii.gz

The MRI is the average brain (MNI152) that comes with nilearn. The moving scan has other
slices (3 mm apart), noise and a different brightness. The error is measured at the corners.
"""
import sys
import time
from pathlib import Path

import numpy as np

from biomedcv import io, volume as vol


def turn(angles):
    a, b, c = np.deg2rad(angles)
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return x @ y @ z


def case(rng, scan, shift, degrees, air):
    """The fixed scan, the moving scan and the true matrix from fixed to moving, in millimetres."""
    length = (np.array(scan.values.shape) - 1) * scan.spacing
    rotation, centre = turn(rng.uniform(-degrees, degrees, 3)), length / 2
    truth = np.column_stack([rotation, centre + rng.uniform(-shift, shift, 3) - rotation @ centre])
    back = np.column_stack([rotation.T, -rotation.T @ truth[:, 3]])
    spacing = (3.0 if scan.spacing[0] < 3 else scan.spacing[0], scan.spacing[1], scan.spacing[2])
    size = [int(a / b) + 1 for a, b in zip(length, spacing)]
    moving = vol.warp(scan, back, vol.Volume(np.broadcast_to(np.float32(0), size), spacing), outside=air).values
    level = 0.05 * np.subtract(*np.percentile(scan.values, (99, 1)))
    fixed = scan.with_values(scan.values + rng.normal(0, level, scan.values.shape).astype(np.float32))
    return fixed, vol.Volume(0.9 * moving + 3 * level + rng.normal(0, level, size).astype(np.float32), spacing), truth


def worst_corner(found, truth, scan):
    length = (np.array(scan.values.shape) - 1) * scan.spacing
    corners = np.array([[a, b, c, 1] for a in (0, length[0]) for b in (0, length[1]) for c in (0, length[2])]).T
    return np.linalg.norm((found - truth) @ corners, axis=0).max()


def simple_itk(fixed, moving):
    import SimpleITK as sitk

    def image(v):
        out = sitk.GetImageFromArray(v.values.astype(np.float32))
        out.SetSpacing(v.spacing[::-1])
        return out

    a, b = image(fixed), image(moving)
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsCorrelation()
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(0.1, 1)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SetInitialTransform(sitk.CenteredTransformInitializer(a, b, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY))
    result = method.Execute(a, b)
    place = lambda p: np.array(result.TransformPoint(tuple(map(float, p[::-1]))))[::-1]
    zero = place(np.zeros(3))
    return np.column_stack([*(place(e) - zero for e in np.eye(3)), zero])


def main(paths, cases=10):
    import nilearn
    mni = Path(nilearn.__file__).parent / "datasets/data/mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz"
    scans = {"MRI, average brain": (io.read_nifti(mni), 0)}
    scans.update({f"CT, {Path(p).name.split('.')[0]}": (io.read_nifti(p), -1000) for p in paths})
    print("| Scan | Movement | Median error | Largest error | Expected error | Time | SimpleITK, median | SimpleITK, largest | SimpleITK, time |")
    print("|---" * 9 + "|")
    for name, (scan, air) in scans.items():
        scan = scan.with_values(scan.values.astype(np.float32))
        for shift, degrees in ((10, 5), (30, 15)):
            ours, theirs, expected, times = [], [], [], [0.0, 0.0]
            for seed in range(cases):
                fixed, moving, truth = case(np.random.default_rng(seed), scan, shift, degrees, air)
                start = time.perf_counter()
                found = vol.align(fixed, moving)
                times[0] += time.perf_counter() - start
                ours.append(worst_corner(found.matrix, truth, scan))
                expected.append(found.error)
                start = time.perf_counter()
                theirs.append(worst_corner(simple_itk(fixed, moving), truth, scan))
                times[1] += time.perf_counter() - start
            print(f"| {name} | up to {shift} mm, {degrees} degrees | {np.median(ours):.2f} mm | {max(ours):.2f} mm | {np.median(expected):.2f} mm | {times[0] / cases:.1f} s "
                  f"| {np.median(theirs):.2f} mm | {max(theirs):.2f} mm | {times[1] / cases:.1f} s |", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
