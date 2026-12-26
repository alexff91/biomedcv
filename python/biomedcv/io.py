"""Read and write medical files. Needs: pip install "biomedcv[files]"

Only the image and its geometry are read. Names and other patient data stay in the files.
"""
from pathlib import Path

import numpy as np

from .volume import Volume


def read_nifti(path):
    """Reads .nii and .nii.gz. The first index runs from the feet to the head, then back to front, left to right."""
    import nibabel
    image = nibabel.as_closest_canonical(nibabel.load(path))
    values = np.asarray(image.dataobj)
    if values.ndim == 4 and values.shape[3] == 1:
        values = values[..., 0]
    if values.ndim != 3:
        raise ValueError(f"the file holds {values.ndim} dimensions, only three are supported")
    order = image.affine[:, [2, 1, 0, 3]]
    return Volume(np.ascontiguousarray(values.transpose(2, 1, 0)), np.linalg.norm(order[:3, :3], axis=0), order)


def write_nifti(volume, path):
    """Saves a volume or a mask at the same place in the patient."""
    import nibabel
    values = volume.values.transpose(2, 1, 0)
    if values.dtype == bool:
        values = values.astype(np.uint8)
    elif values.dtype in (np.int64, np.uint64, np.float16):
        values = values.astype(np.int32 if values.dtype.kind in "iu" else np.float32)
    affine = np.diag([*volume.spacing, 1.0]) if volume.affine is None else np.asarray(volume.affine)
    nibabel.save(nibabel.Nifti1Image(values, affine[:, [2, 1, 0, 3]]), path)


def read_dicom(folder, series=None):
    """Reads one CT or MRI series from a folder, in any order of the files.

    CT values are Hounsfield units. Missing slices, double slices and mixed sizes are an error,
    because lengths and volumes would be wrong. `series` is the series number if there are several.
    """
    import pydicom
    found = {}
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file()):
        try:
            data = pydicom.dcmread(path)
        except (pydicom.errors.InvalidDicomError, OSError):
            continue
        if "PixelData" in data and "ImagePositionPatient" in data and "ImageOrientationPatient" in data:
            found.setdefault(data.SeriesInstanceUID, []).append(data)
    if series is not None:
        found = {k: s for k, s in found.items() if str(s[0].get("SeriesNumber")) == str(series)}
    if len(found) != 1:
        numbers = sorted(f"{s[0].get('SeriesNumber')} ({len(s)} slices)" for s in found.values())
        raise ValueError(f"found several series, choose one with `series`: {', '.join(numbers)}" if found
                         else "no slices with a position were found")
    (slices,) = found.values()
    first = slices[0]
    along_row, along_column = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(along_row, along_column)
    pixel = np.array(first.PixelSpacing, float)
    for s in slices:
        if int(s.get("NumberOfFrames", 1)) != 1 or s.get("SamplesPerPixel", 1) != 1:
            raise ValueError("files with several frames or colours are not supported")
        if (s.Rows, s.Columns) != (first.Rows, first.Columns) or not np.allclose(np.array(s.PixelSpacing, float), pixel, rtol=1e-3) \
                or not np.allclose(np.array(s.ImageOrientationPatient, float), first.ImageOrientationPatient, atol=1e-3):
            raise ValueError("the slices have different sizes or directions")
    if len(slices) < 2:
        raise ValueError("a volume needs at least two slices")
    slices.sort(key=lambda s: float(normal @ np.array(s.ImagePositionPatient, float)))
    place = np.array([normal @ np.array(s.ImagePositionPatient, float) for s in slices])
    steps = np.diff(place)
    step = float(np.median(steps))
    if steps.min() < 1e-3:
        raise ValueError("two slices have the same position")
    if np.abs(steps - step).max() > max(0.02 * step, 0.01):
        where = int(np.abs(steps - step).argmax())
        raise ValueError(f"the slices are not evenly spaced: {steps[where]:.2f} mm after slice {where + 1}, usually {step:.2f} mm")
    values = np.stack([s.pixel_array * float(s.get("RescaleSlope", 1)) + float(s.get("RescaleIntercept", 0)) for s in slices])
    affine = np.eye(4)
    shift = np.array(slices[-1].ImagePositionPatient, float) - np.array(slices[0].ImagePositionPatient, float)
    affine[:3, 0] = shift / (len(slices) - 1)
    affine[:3, 1], affine[:3, 2] = along_column * pixel[0], along_row * pixel[1]
    affine[:3, 3] = np.array(slices[0].ImagePositionPatient, float)
    if np.linalg.norm(affine[:3, 0]) > 1.01 * step:
        raise ValueError("the scanner was tilted (gantry tilt): the slices are shifted against each other")
    affine[:2] *= -1  # DICOM counts to the left and back, NIfTI to the right and front
    return Volume(values.astype(np.float32), (step, *pixel), affine)
