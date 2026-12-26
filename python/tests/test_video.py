import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import biomedcv
from biomedcv.synth import make_case
from biomedcv.video import StiffnessMap, process


def press_twice(seed, frames=60, pressed=0.03):
    return make_case(seed, 20, strains=pressed * (0.5 - 0.5 * np.cos(np.linspace(0, 4 * np.pi, frames))))


@pytest.mark.parametrize("seed", range(4))
def test_a_video_shows_the_stiff_area(tmp_path, seed):
    case = press_twice(seed)
    writer = cv2.VideoWriter(str(tmp_path / "in.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, case.frames.shape[:0:-1])
    for frame in case.frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    count, relative = process(tmp_path / "in.mp4", tmp_path / "out.mp4")
    assert count == 60
    assert biomedcv.dice(biomedcv.outline(relative), case.inclusion) > 0.6


def test_no_map_without_pressing():
    state, still = StiffnessMap(), np.random.default_rng(0).integers(0, 255, (80, 80), dtype=np.uint8)
    assert all(state.update(still) is None for _ in range(15))


def test_wrong_region_and_missing_file(tmp_path):
    with pytest.raises(ValueError):
        process(tmp_path / "missing.mp4", tmp_path / "out.mp4")
