import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from approaching_car import FPS, look, scene  # noqa: E402


@pytest.mark.parametrize("size, seconds", [(80, 1.5), (150, 2.5), (240, 1.0)])
def test_time_to_contact(size, seconds):
    frames, areas = scene(3, size, seconds)
    early, likely, late = look(frames, areas[0])
    assert likely / FPS == pytest.approx(seconds, rel=0.15)
    assert early < likely < late


@pytest.mark.parametrize("seconds", [1e6, -3])
def test_no_warning_when_the_car_does_not_come_closer(seconds):
    frames, areas = scene(4, 150, seconds)
    answer = look(frames, areas[0])
    assert answer is None or answer[1] / FPS > 30
