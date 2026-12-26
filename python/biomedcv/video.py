"""Show stiff areas in an ultrasound video recorded while the tissue is pressed.

    biomedcv-stiffness input.mp4 output.mp4 --roi 40 60 200 160

Red areas are deformed less than ordinary tissue, blue areas more. The black line is
the largest stiff area. Needs OpenCV: pip install "biomedcv[video]"
"""
import argparse

import cv2
import numpy as np

from .strain import StrainPool, axial_strain, outline

EDGE = 16  # pixels at the border where strain is not reliable


def dense_movement(first, second):
    """Movement along depth for every pixel, from OpenCV optical flow.

    It is better than block matching when the tissue moves less than half a pixel.
    """
    flow = cv2.calcOpticalFlowFarneback(first, second, None, pyr_scale=0.5, levels=3, winsize=21,
                                        iterations=5, poly_n=7, poly_sigma=1.5, flags=0)
    return flow[..., 1]


class StiffnessMap:
    """Map of relative strain that grows better with every frame."""

    def __init__(self, gap=5, memory=0.98):
        self.gaps = (gap, 2 * gap)  # each frame is compared with two earlier frames
        self.memory, self.recent, self.pool = memory, [], None

    def update(self, grey):
        """Add one grey 8-bit image. Returns the map, or None if the tissue moved too little so far."""
        if self.pool is None:
            self.pool = StrainPool(grey.shape, self.memory)
        for gap in self.gaps:
            if len(self.recent) >= gap:
                self.pool.add(axial_strain(dense_movement(self.recent[-gap], grey)))
        self.recent = (self.recent + [grey])[-self.gaps[-1]:]
        return self.pool.map()


def draw(frame, roi, relative):
    x, y, w, h = roi
    stiff = (255 * (1 - np.clip(relative, 0, 2) / 2)).astype(np.uint8)
    colour = cv2.applyColorMap(stiff, cv2.COLORMAP_JET)
    area = frame[y + EDGE:y + h - EDGE, x + EDGE:x + w - EDGE]
    area[:] = cv2.addWeighted(area, 0.6, colour[EDGE:-EDGE, EDGE:-EDGE], 0.4, 0)
    edges, _ = cv2.findContours(outline(relative).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(frame[y:y + h, x:x + w], edges, -1, (0, 0, 0), 1)
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (255, 255, 255), 1)
    return frame


def process(source, target, roi=None, gap=5):
    """Process a video file. Returns the number of frames and the last map."""
    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise ValueError(f"cannot open the video: {source}")
    width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x, y, w, h = roi or (0, 0, width, height)
    if x < 0 or y < 0 or min(w, h) < 4 * EDGE or x + w > width or y + h > height:
        raise ValueError(f"the region must be inside {width} x {height} and at least {4 * EDGE} pixels wide and high")
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), video.get(cv2.CAP_PROP_FPS) or 25, (width, height))
    if not writer.isOpened():
        raise ValueError(f"cannot write the video: {target}")
    state, count, relative = StiffnessMap(gap), 0, None
    while True:
        ok, frame = video.read()
        if not ok:
            break
        relative = state.update(cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY))
        writer.write(frame if relative is None else draw(frame, (x, y, w, h), relative))
        count += 1
    video.release()
    writer.release()
    return count, relative


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--gap", type=int, default=5, help="frames between the compared images")
    options = parser.parse_args()
    if options.gap < 1:
        parser.error("--gap must be 1 or more")
    try:
        count, relative = process(options.input, options.output, options.roi, options.gap)
    except ValueError as problem:
        parser.error(str(problem))
    print(f"{count} frames processed")
    if relative is None:
        print("The tissue moved too little, so no map was drawn. Try a larger --gap.")


if __name__ == "__main__":
    main()
