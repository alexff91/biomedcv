"""Count cells, with and without separating the ones that touch.

    pip install scikit-image pooch
    python count_cells.py
"""
import numpy as np
from skimage import data

import biomedcv
from biomedcv.synth import make_cells


def main(seeds=range(200, 220)):
    lines = ["| Share of touching cells | True number | Without separation | With separation | Mean error | Cells found (IoU above 0.5) |", "|---" * 6 + "|"]
    for touching in (0.0, 0.4, 0.7):
        rows = []
        for seed in seeds:
            image, truth = make_cells(seed, touching=touching)
            labels, count, _ = biomedcv.find_cells(image)
            good = 0
            for t in range(1, truth.max() + 1):
                inside = truth == t
                best = np.bincount(labels[inside]).argmax()
                good += best > 0 and biomedcv.counts(labels == best, inside).iou > 0.5
            rows.append((truth.max(), biomedcv.label(labels > 0)[1], count, abs(count - truth.max()), good / truth.max()))
        true, joined, count, error, good = np.mean(rows, axis=0)
        lines.append(f"| {touching:.0%} | {true:.0f} | {joined:.1f} | {count:.1f} | {error:.1f} | {good:.1%} |")
    print("\n".join(lines))
    labels, count, confidence = biomedcv.find_cells(data.human_mitosis())
    print(f"\nReal image (human_mitosis from scikit-image): {count} nuclei, threshold confidence {confidence:.2f}.")


if __name__ == "__main__":
    main()
