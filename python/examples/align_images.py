"""How often are two images aligned correctly? Real images, moved by a known amount, with noise.

    pip install opencv-python-headless pydicom scikit-image pooch
    python align_images.py

A result is correct if no corner of the image is wrong by more than one pixel.
"""
import cv2
import numpy as np

import biomedcv
from other_images import IMAGES, to_8bit


def case(rng, image, shift, turn):
    """The fixed image, the moving image and the true matrix (rows first)."""
    height, width = image.shape
    a = np.deg2rad(rng.uniform(-turn, turn))
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    centre = np.array([(height - 1) / 2, (width - 1) / 2])
    move = rng.uniform(-shift, shift, 2) * [height, width]
    truth = np.column_stack([rotation, centre + move - rotation @ centre])
    # moving(p) = image(inverse of truth at p)
    back = np.column_stack([rotation.T, -rotation.T @ truth[:, 2]])
    moving = biomedcv.warp(image, back, outside=float(np.median(image)))
    noisy = [np.clip(x + rng.normal(0, 8, x.shape), 0, 255).astype(np.uint8) for x in (image.astype(float), 0.8 * moving + 20.0)]
    return noisy[0], noisy[1], truth


def worst_corner(found, truth, shape):
    corners = np.array([[r, c, 1] for r in (0, shape[0] - 1) for c in (0, shape[1] - 1)], float).T
    return np.hypot(*((found - truth) @ corners)).max()


def opencv(fixed, moving):
    try:
        _, m = cv2.findTransformECC(fixed, moving, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-6), None, 5)
    except cv2.error:
        return None
    return np.array([[m[1, 1], m[1, 0], m[1, 2]], [m[0, 1], m[0, 0], m[0, 2]]])  # columns first to rows first


def main(cases=20):
    lines = ["| Image | Small movement | Large movement | OpenCV, small | OpenCV, large | Wrong, and the expected error was below 0.5 |", "|---" * 6 + "|"]
    for name, load in IMAGES.items():
        image = to_8bit(load())[:512, :512]
        cells, sure = {}, 0
        for size, (shift, turn) in {"small": (0.05, 5), "large": (0.2, 15)}.items():
            ours, theirs = [], []
            for seed in range(cases):
                fixed, moving, truth = case(np.random.default_rng(seed), image, shift, turn)
                try:
                    found = biomedcv.align(fixed, moving)
                    good = worst_corner(found.matrix, truth, image.shape) < 1
                    sure += not good and found.confidence > 0.8 and found.error < 0.5
                except ValueError:
                    good = False
                ours.append(good)
                m = opencv(fixed, moving)
                theirs.append(m is not None and worst_corner(m, truth, image.shape) < 1)
            cells[size] = np.mean(ours), np.mean(theirs)
        lines.append(f"| {name} | {cells['small'][0]:.0%} | {cells['large'][0]:.0%} | {cells['small'][1]:.0%} | {cells['large'][1]:.0%} | {sure} of {2 * cases} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
