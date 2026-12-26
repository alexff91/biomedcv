"""Does the tracker work outside ultrasound? Real images are moved by a known field and get noise.

    pip install opencv-python-headless pydicom scikit-image pooch
    python other_images.py
"""
import cv2
import numpy as np
import pydicom
from pydicom.data import get_testdata_file
from skimage import data

import biomedcv


def to_8bit(image):
    low, high = np.percentile(image, (1, 99))
    return (np.clip((image.astype(np.float32) - low) / (high - low), 0, 1) * 255).astype(np.uint8)


IMAGES = {
    "CT, body": lambda: pydicom.dcmread(get_testdata_file("CT_small.dcm")).pixel_array,
    "MRI, small sample": lambda: pydicom.dcmread(get_testdata_file("MR_small.dcm")).pixel_array,
    "MRI, brain": lambda: data.brain()[5],
    "Microscopy, cell nuclei": lambda: data.cells3d()[30, 1],
    "Microscopy, dividing cells": lambda: data.human_mitosis(),
    "Microscopy, one cell": lambda: data.cell(),
    "Histology, stained tissue": lambda: data.immunohistochemistry().mean(-1),
    "Histology, skin": lambda: data.skin().mean(-1),
    "Retina photo": lambda: data.retina().mean(-1),
}


def main():
    rng = np.random.default_rng(0)
    lines = ["| Image | No tracking | All points | Trusted points | Share trusted | After filling | Optical flow |", "|---" * 7 + "|"]
    for name, load in IMAGES.items():
        image = to_8bit(load())[:512, :512]
        height, width = image.shape
        r, c = np.mgrid[0:height, 0:width].astype(np.float32)
        down = (3 * np.sin(2 * np.pi * c / width) * np.cos(np.pi * r / height)).astype(np.float32)
        right = (2 * np.cos(2 * np.pi * r / height)).astype(np.float32)
        moved = cv2.remap(image, c - right, r - down, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        noisy = [np.clip(x + rng.normal(0, 8, x.shape), 0, 255).astype(np.uint8) for x in (image.astype(float), moved.astype(float))]

        def error(m):  # tracking goes from the moved image back, so the truth is the opposite field
            return np.hypot(m.down + down[::4, ::4], m.right + right[::4, ::4])[4:-4, 4:-4]

        found = biomedcv.track(noisy[1], noisy[0])
        flow = cv2.calcOpticalFlowFarneback(noisy[1], noisy[0], None, 0.5, 3, 21, 5, 7, 1.5, 0)[::4, ::4]
        raw, trusted = error(found), found.confidence[4:-4, 4:-4] > 0.7
        filled = error(biomedcv.fill_unsure(found))
        lines.append(f"| {name} | {np.hypot(down, right).mean():.2f} | {raw.mean():.2f} | {raw[trusted].mean():.2f} | "
                     f"{trusted.mean():.0%} | {filled.mean():.2f} | {error(biomedcv.Motion(flow[..., 1], flow[..., 0], None, 4)).mean():.2f} |")
    print("Mean error in pixels. Lower is better.\n\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
